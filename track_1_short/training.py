"""Training state that changes per step: schedule application and optimizer stepping."""
import copy
from collections.abc import Callable

import os
import json

import torch
import torch.distributed as dist

from track_1_short.config import BLOCK_SIZE, VIRTUAL_SEQ_CAP, paired_window_tokens, short_bwd_window_tokens
from track_1_short.model.gpt import ForwardScheduleConfig
from track_1_short.ngram_table import NGRAM_ADAM_PERIOD4_START, NGRAM_ADAM_PERIOD8_START, smooth
from track_1_short.optim.anvil import RAIL_ENGAGE_STEP, RAIL_FAST_BETA, RAIL_FAST_WEIGHT, AnvilAndAdam, AnvilBank
from track_1_short.perf.row_prefetch import RowPrefetch
from track_1_short.sampled_softmax import SampledLoss
from track_1_short.schedule import TrainingSchedule, get_rail_beta

# value_embeds' Adam (record #360). It updates on the n-gram table's events (ngram_table.is_update_step:
# every odd step, then every 4th from NGRAM_ADAM_PERIOD4_START); from there one event stands for two, so
# both betas are squared and the weight-decay multiplier doubles, as for the table.
VALUE_EMBED_LR_MUL = 70.0
VALUE_EMBED_BETAS = (0.75, 0.95)
VALUE_EMBED_WD_MUL = 5.0
VALUE_EMBED_WD_MUL_PERIOD4 = 10.0
VALUE_EMBED_WD_MUL_PERIOD8 = 10.0
VALUE_EMBED_LR_SCALE_PERIOD8 = 2.0 ** 0.5


def value_embed_betas_and_wd_mul(step: int) -> tuple[tuple[float, float], float, float]:
    if step >= NGRAM_ADAM_PERIOD8_START:
        return (VALUE_EMBED_BETAS[0] ** 4, VALUE_EMBED_BETAS[1] ** 4), VALUE_EMBED_WD_MUL_PERIOD8, VALUE_EMBED_LR_SCALE_PERIOD8
    if step >= NGRAM_ADAM_PERIOD4_START:
        return (VALUE_EMBED_BETAS[0] ** 2, VALUE_EMBED_BETAS[1] ** 2), VALUE_EMBED_WD_MUL_PERIOD4, 1.0
    return VALUE_EMBED_BETAS, VALUE_EMBED_WD_MUL, 1.0


class TrainingManager():
    """
    Manages the AnvilAndAdam for all parameters with explicit ordering.
        1. Scalars are given higher momentum terms to smooth learning @ChrisJMcCormick
        2. Adam optimizers are only stepped on odd steps @classiclarryd
        3. Explicit scatter_order and work_order for communication scheduling (no backward hooks); the
           bank gathers are waited by the caller, right before their first reader (perf/deferred_gathers.py)
        4. ANVIL's fast-rail beta has a linear warmup and cooldown (get_rail_beta); the twin-rail
           blend engages at RAIL_ENGAGE_STEP
        5. Learning rates follow a linear decay schedule
        6. Embed is tied to lm_head until split step (the extension stage), then untied @classiclarryd
        7. The n-gram table is not a model parameter: it has its own row-sparse Adam (NgramTable) on
           its own cadence (ngram_table.is_update_step), from the same base lr, weight decay and eps,
           run inside the optimizer step's comms schedule (RowPrefetch.optimizer_event)
        8. value_embeds is an Adam parameter, but it updates on the n-gram table's cadence, with a
           row-sparse gradient exchange and replica pull (perf/value_embed_pull.py) inside the same
           event; step() itself never sees its gradient. Its betas and wd_mul follow the cadence
           (value_embed_betas_and_wd_mul)
    """
    def __init__(self, model, schedule: TrainingSchedule, bank_update: Callable[[AnvilBank], None],
                 moe_publish: Callable[[], list], late_group: dist.ProcessGroup | None = None):
        """bank_update: how the optimizer runs each ANVIL bank's update (AnvilBankGraphs.update).
        moe_publish: the expert bank's fp8 publication after its update (Fp8RefreshGraphs.publish_moe).
        late_group: the n-gram table's communicator, where the big reduce-scatters queue (optim/anvil.py)."""
        self.model = model
        self.schedule = schedule

        # - Ordering dictates when to launch reduce/reduce_scatter operations
        # - "sharded" parameters use reduce_scatter/all_gather and "replicated" ones use all_reduce
        # - lr_mul and wd_mul are per-parameter learning rate and weight decay multipliers
        self.param_table = {
            "qk_bank":        {"optim": "anvil",   "comms": "sharded",    "adam_betas": None},
            "vo_bank":        {"optim": "anvil",   "comms": "sharded",    "adam_betas": None},
            "mlp_bank":       {"optim": "anvil",   "comms": "sharded",    "adam_betas": None},
            "moe_bank":       {"optim": "anvil",   "comms": "sharded",    "adam_betas": None},
            "parallel_factors": {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99],
                                 "lr_mul": float(os.environ.get("PR416_FACTOR_LR", "0.35")), "wd_mul": 0.0},
            "moe_router":     {"optim": "adam",    "comms": "replicated", "adam_betas": [0.9,  0.99], "lr_mul": 1.0,  "wd_mul": 0.0},
            "scalars":        {"optim": "adam",    "comms": "replicated", "adam_betas": [0.9,  0.99], "lr_mul": 5.0,  "wd_mul": 0.0},
            "smear_gate":     {"optim": "adam",    "comms": "replicated", "adam_betas": [0.9,  0.99], "lr_mul": 0.01, "wd_mul": 0.0},
            "ve_gate_bank":   {"optim": "adam",    "comms": "replicated", "adam_betas": [0.9,  0.99]},
            "lm_head":        {"optim": "adam",    "comms": "sharded",    "adam_betas": [0.65, 0.95], "wd_mul": 150.},
            "post_lambdas":   {"optim": "adam",    "comms": "replicated",     "adam_betas": [0.9,  0.95], "lr_mul": 1.0,  "wd_mul": 0.0},
            "resid_lambdas":  {"optim": "adam",    "comms": "replicated",     "adam_betas": [0.9,  0.95], "lr_mul": 5.0,  "wd_mul": 0.0},
            "value_embeds":   {"optim": "adam",    "comms": "sharded",    "adam_betas": list(VALUE_EMBED_BETAS), "lr_mul": VALUE_EMBED_LR_MUL, "wd_mul": VALUE_EMBED_WD_MUL},
            "embed":          {"optim": "adam",    "comms": "sharded",    "adam_betas": [0.5,  0.95], "wd_mul": 150.},
        }

        # ---- MUDD parameter overrides ----
        self.param_table.update({
            "mudd_w1":    {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.25},
            "mudd_w2":    {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.25},
            "mudd_w2g":   {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.25},
            "mudd_b2":    {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.25, "wd_mul": 0.0},
            "mudd_gate_w1": {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.1},
            "mudd_gate_w2": {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.1},
            "mudd_gate_b2": {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.1, "wd_mul": 0.0},
            "_mudd_gate_scale": {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.1, "wd_mul": 0.0},
        })

        # ---- CPLM parameters (PR #379): replicated Adam like the other small heads. The copy pointer's q/k bank and sink
        # key at lr_mul 1; the sink key and the q gain without weight decay.
        self.param_table.update({
            "copy_qk_bank": {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99]},
            "copy_k_sink":  {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "wd_mul": 0.0},
            "copy_qk_gain": {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "wd_mul": 0.0},
            "ssmax_scale":  {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.5, "wd_mul": 0.0},
        })

        # NCCL runs one stream in enqueue order and future.wait() is a stream wait, so scatter_order is
        # the comms schedule (record #360). The replicated params are all-reduced as one flat buffer ahead
        # of all of these (perf/replicated_adam.py); their entries here only name them. The labels in
        # optim/anvil.py RS_LATE_LABELS (mlp_bank, lm_head, moe_bank) are launched later than their place here, behind
        # the n-gram gradient exchange, in work_order's order; value_embeds' entry only names the sparse tables.
        # moe_bank sits after embed; moe_router (replicated) and the CPLM parameters (replicated) are named last.
        self.scatter_order = [
            "qk_bank", "vo_bank", "mlp_bank",
            "value_embeds",  # the row-sparse gradient exchanges of both tables (optim/anvil.py SparseUpdate)
            "lm_head", "embed", "moe_bank",
            "scalars", "ssmax_scale", "smear_gate", "ve_gate_bank", "post_lambdas", "resid_lambdas",
            "mudd_w1", "mudd_w2", "mudd_w2g", "mudd_b2", "mudd_gate_w1", "mudd_gate_w2", "mudd_gate_b2",
            "_mudd_gate_scale", "parallel_factors", "moe_router", "copy_qk_bank", "copy_k_sink", "copy_qk_gain",
        ]
        # work_order is the compute schedule (record #360):
        # - qk_bank and vo_bank first: their gathers are the first ones the next step's fp8 refresh waits
        #   for (perf/deferred_gathers.py), and Phase 3's lm_head wait queues behind only these two
        # - value_embeds next: both tables' row-sparse updates, then their row serves, queued ahead of the
        #   mlp_bank gather. The n-gram table is the long chain of the step (gradient exchange -> merge +
        #   Adam -> pull) and its update runs the moment its gradients land: only the two attention banks
        #   (tiny compute, reduce-scatters that finish first) go before it, and the rest of the dense work
        #   (lm_head, the fused scalars, mlp_bank, the lm_head -> embed copy) runs while the pull is in flight
        # - lm_head must complete before embed sync (when tied)
        # - the replicated params (one fused update at the first of them, the MoE router and the CPLM pointer among
        #   them: the position of the latter is free, they sit after resid_lambdas), then the
        #   experts' update and fp8 publication before mlp_bank's, so their rows land first and the column-major
        #   cache is built while mlp_bank's gather (the largest, last) still runs
        # The reduce-scatters of RS_LATE_LABELS (lm_head, moe_bank, mlp_bank) queue in this order.
        self.work_order = [
            "qk_bank", "vo_bank", "value_embeds", "lm_head", "embed",
            "scalars", "ssmax_scale", "smear_gate", "ve_gate_bank", "mudd_b2", "mudd_gate_b2", "_mudd_gate_scale",
            "post_lambdas", "resid_lambdas", "copy_qk_bank", "copy_k_sink", "copy_qk_gain", "mudd_w2", "mudd_w2g", "mudd_gate_w2", "mudd_w1", "mudd_gate_w1",
            "parallel_factors", "moe_router", "moe_bank", "mlp_bank",
        ]

        # The first replicated label launches their shared update, before the tied head.
        self.work_order.remove("scalars")
        self.work_order.insert(self.work_order.index("lm_head"), "scalars")

        self.adam_defaults = adam_defaults = dict(
            lr=0.008,
            eps=1e-10,
            weight_decay=0.005,
        )

        anvil_defaults = dict(
            lr=0.023,
            momentum=0.95,      # Nesterov lookahead; get_rail_beta rewrites it every step
            beta2=0.9,          # lane-energy EMA decay for the equalizer
            weight_decay=2.25,
        )

        self.global_lr_gain = float(os.environ.get("SPEEDRUN_GLOBAL_LR", "1"))
        self.adam_lr_gain = float(os.environ.get("SPEEDRUN_ADAM_LR", "1"))
        self.ngram_lr_gain = float(os.environ.get("SPEEDRUN_NGRAM_LR","1"))
        assert 0 < self.ngram_lr_gain <= 4
        component_rates = json.loads(os.environ.get("SPEEDRUN_COMPONENT_RATES","{}"))
        for name, multiplier in component_rates.items():
            assert name in self.param_table and 0 < multiplier <= 4
            cfg = self.param_table[name]
            cfg["lr_mul"] = cfg.get("lr_mul", 1.) * multiplier
        group = os.environ.get("SPEEDRUN_LR_GROUP", "")
        gain = float(os.environ.get("SPEEDRUN_GROUP_GAIN", "1"))
        anvil_names = {name for name, cfg in self.param_table.items() if cfg["optim"] == "anvil"}
        selected = anvil_names if group == "anvil" else set(filter(None, group.split(",")))
        if selected - anvil_names or not (0 < gain <= 8 and 0 < self.global_lr_gain <= 8):
            raise ValueError((group, gain, self.global_lr_gain))
        for name in selected:
            cfg = self.param_table[name]
            cfg["lr_mul"] = cfg.get("lr_mul", 1.) * gain

        self.parity_lr = (
            float(os.environ.get("EVEN_ANVIL_LR", "1")),
            float(os.environ.get("ODD_ANVIL_LR", "1")),
        )
        assert all(0 < multiplier <= 2 for multiplier in self.parity_lr)

        self.optimizer = AnvilAndAdam(
            model.named_parameters(),
            param_table=self.param_table,
            scatter_order=self.scatter_order,
            work_order=self.work_order,
            adam_defaults=adam_defaults,
            anvil_defaults=anvil_defaults,
            bank_update=bank_update,
            moe_publish=moe_publish,
            late_group=late_group,
        )

        # Split embed from lm_head at the extension stage (on an odd step so Adam updates)
        self.split_step = self.schedule.split_step

        self.reset()

    def apply_final_ws_ext(self):
        self.ws_long = self.schedule.ws_post_yarn_ext
        self.model.update_ssmax_window(self.ws_short * BLOCK_SIZE, self.ws_long * BLOCK_SIZE)

    def get_forward_args(self, sampled_loss: SampledLoss | None = None):
        return ForwardScheduleConfig(
            mtp_weights = self.mtp_weights,
            prefix_weight = self.prefix_weight,
            ws_short = self.ws_short * BLOCK_SIZE,
            ws_long = self.ws_long * BLOCK_SIZE,
            ws_paired = self.ws_paired,
            ws_short_bwd = self.ws_short_bwd,
            # The loader cuts documents longer than VIRTUAL_SEQ_CAP into attention segments.
            train_max_seq_len = min(self.train_max_seq_len, VIRTUAL_SEQ_CAP),
            sampled_loss = sampled_loss,
        )

    def is_adam_step(self, step: int):
        """Adam params are only updated on odd steps."""
        return step % 2 == 1

    def get_transition_steps(self):
        return sorted({start for start, _ in self.schedule.boundaries[1:]} | set(self.schedule.window_change_steps()))

    def advance_schedule(self, step: int):
        stage, _ = self.schedule.lookup(step)
        old_ws_short = self.ws_short
        self.ws_short, new_ws_long = self.schedule.window_sizes(step)
        if new_ws_long != self.ws_long:
            # Each rotary table follows the window its layers attend over (record #360; the window
            # sizes only change together, at the ws_long changes).
            self.model.yarn_wide.apply(self.ws_long * BLOCK_SIZE, new_ws_long * BLOCK_SIZE)
            for yarn in (self.model.yarn, self.model.yarn_paired_head):
                yarn.apply(old_ws_short * BLOCK_SIZE, self.ws_short * BLOCK_SIZE)
        if new_ws_long != self.ws_long or self.ws_short != old_ws_short:
            self.model.update_ssmax_window(self.ws_short * BLOCK_SIZE, new_ws_long * BLOCK_SIZE)

        self.train_max_seq_len = stage.train_max_seq_len
        self.ws_long = new_ws_long
        self.ws_paired = paired_window_tokens(stage, self.ws_short)
        self.ws_short_bwd = short_bwd_window_tokens(stage, self.ws_short)
        self.mtp_weights = self.schedule.mtp_weights[step]
        self.prefix_weight = self.schedule.prefix_weights[step]

    def step_optimizers(self, step: int, row_prefetch: RowPrefetch,
                        deferred_labels: frozenset[str]) -> dict[str, torch.futures.Future]:
        """The optimizer step; returns the gathers of `deferred_labels` it left in flight."""
        # Apply Geo only to the feed-forward banks. Let the zero-initialized
        # output projections establish their scale before rotating them.
        gains = (0.25, 0.7)
        matrix_lr_gain = 1.15
        if step >= round(0.61 * self.schedule.total_steps):
            gains = (0.25, 0.625)
            matrix_lr_gain = 1.075
        self.optimizer.geo_gains = gains + ((1., 1.) if step < 64 else gains)
        step_lr = self.schedule.get_lr(step) * self.global_lr_gain
        rail_beta = get_rail_beta(step, self.schedule.total_steps)
        # Before the engage step ANVIL reads the fast rail alone, on the scheduled beta.
        if step >= RAIL_ENGAGE_STEP:
            self.optimizer.set_rails(fast_beta=RAIL_FAST_BETA, fast_weight=RAIL_FAST_WEIGHT)
        else:
            self.optimizer.set_rails(fast_beta=rail_beta, fast_weight=1.0)
        do_adam = self.is_adam_step(step)

        # Update learning rates and momentum for all params
        for param, p_cfg in self.optimizer.param_cfgs.items():
            p_cfg.lr = p_cfg.initial_lr * step_lr * (self.adam_lr_gain if p_cfg.optim == "adam" else 1.)
            if p_cfg.optim == "anvil":
                p_cfg.lr *= self.parity_lr[step % 2] * matrix_lr_gain
                p_cfg.momentum = rail_beta
            elif p_cfg.label == "embed":
                # Refresh the input embedding's inherited second moment just after untie.
                age = step - self.split_step
                refresh = (1.0 - smooth(age / 96.0)) * smooth(age / 12.0) if do_adam and 0 < age < 96 else 0.0
                p_cfg.adam_betas = (0.5, 0.95 - 0.032 * refresh)
            elif p_cfg.label == "value_embeds":
                # By step, not by the run's cadence: warmup (which updates on every Adam step) then
                # compiles the Adam step for all beta pairs.
                p_cfg.adam_betas, p_cfg.wd_mul, ve_lr_scale = value_embed_betas_and_wd_mul(step)
                p_cfg.lr *= ve_lr_scale

        table_event = row_prefetch.optimizer_event(step, lr=self.adam_defaults["lr"] * step_lr * self.adam_lr_gain * self.ngram_lr_gain,
                                                   weight_decay=self.adam_defaults["weight_decay"],
                                                   eps=self.adam_defaults["eps"])
        deferred = self.optimizer.step(do_adam=do_adam, sparse_update=table_event, deferred_labels=deferred_labels)

        # At split step: copy lm_head optimizer state to embed and mark as split
        if step == self.split_step:
            self.optimizer.copy_lm_state_to_embed()
        return deferred

    def reset(self, state=None):
        if state is not None:
            self.optimizer.load_state_dict(state)

        # Reset ANVIL velocity/lane state and split_embed state
        self.optimizer.reset()

        stage, _ = self.schedule.lookup(0)
        self.ws_short, self.ws_long = self.schedule.window_sizes(0)
        self.ws_paired = paired_window_tokens(stage, self.ws_short)
        self.ws_short_bwd = short_bwd_window_tokens(stage, self.ws_short)
        self.train_max_seq_len = stage.train_max_seq_len
        for yarn in (self.model.yarn, self.model.yarn_paired_head, self.model.yarn_wide):
            yarn.reset()
        self.model.update_ssmax_window(self.ws_short * BLOCK_SIZE, self.ws_long * BLOCK_SIZE)

    def get_state(self):
        return copy.deepcopy(self.optimizer.state_dict())
