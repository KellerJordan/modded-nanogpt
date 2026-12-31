"""NanoGPT speedrun, track 1: train a GPT-2 small-scale model to 3.28 FineWeb val loss on 8xH100.

Launch: torchrun --standalone --nproc_per_node=8 train_gpt.py

This file is the outline of the whole run. The model, optimizer, data and schedules live in
the `track_1_short/` package; `track_1_short/perf/` holds the kernels and precision tricks that make it
fast, and can be skipped when reading for the algorithm.

Beyond record #360 (the base trainer), this run adds:
  * a top-1 mixture of experts in place of the MLP on layers 1, 3, 5, 6 and 8: 8 routed relu^2 experts of hidden size
    1024 (dropless, softmax router, Switch load-balancing loss 0.01), every GEMM one grouped fp8 launch
    (track_1_short/model/moe.py, perf/kernels/moe_mlp.py). The experts are one ANVIL bank, moe_bank, sharded over the 8
    ranks and all-gathered as e4m3 rows (the owners quantize right after the update); the bank's cascade runs at
    Frobenius margin 1.1 against the dense banks' 1.05. mlp_bank keeps only the slots something reads: the dense layers
    0, 2, 4, 10 and layer 8's parallel MLP, padded to 8 slots. The optimizer's polar cascade has four maps instead of record #360's six;
  * a copy-sink pointer mixture on the output distribution (CPLM, PR #379; perf/kernels/cplm.py): the next-token
    distribution mixes the LM softmax with a one-head pointer over the document's previous tokens, inside the fused CE
    kernels, and the sampled-softmax steps sample the lm_head weight gradient (PR #371/#382; perf/kernels/sampled_head.py).
    The final validation also drops the tokens the tokenizer never emits after the previous one (canonical mask, PR #350);
  * n-gram hashes over PR #375's normalized token ids (track_1_short/ngram_norm_map.py), with the table's rows
    interleaved so every owner shard holds half bigram, half trigram rows. The table's exchange has a communicator of its
    own: gradients go out as fp16 views with no send copy, the owner merges each row's entries in a fixed order inside the
    Adam kernel, the pulled rows are received straight into the row cache, and the big dense reduce-scatters (lm_head,
    moe_bank, mlp_bank) queue behind it on that communicator;
  * layer 9 skipped whole (layer 7 already was), layer 4 without attention, and no attention output gate on layers 3 and 10;
  * a run of 981 scheduled + 52 growth + 20 extension = 1053 steps, with all ranks aligned by a barrier right before the
    clock starts (PRs #390/#391: no rank's clock runs while it waits for another rank's pre-clock work).
"""
import os
import sys

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

from track_1_short.run_log import log_environment, read_source, start_run_log

# Read the source ASAP, for the run log.
code = read_source(sys.argv[0])

import copy
import functools
import gc
import time

import torch

torch.empty(
    1, device=f"cuda:{os.environ['LOCAL_RANK']}", requires_grad=True
).backward()  # prevents a bug on some systems
import torch._dynamo as dynamo
import torch.distributed as dist
from torch import nn

# torch._inductor.config.coordinate_descent_tuning = True # we have banned this flag for new records because it causes compilation to take 30min
from track_1_short.canonical_mask import BackgroundCanonicalMask
from track_1_short.config import (
    LR_COOLDOWN_FRAC,
    PAIRED_REACH_STAGES,
    SPLIT_EMBED_STAGE,
    TRAINING_STAGES,
    WS_POST_YARN_EXT,
    Hyperparameters,
)
from track_1_short.data import FirstShardStart, ScheduledBatches, ValPrefetch, cu_seqlens_rows, distributed_data_generator
from track_1_short.distributed import setup_distributed
from track_1_short.exact_levers import LEVERS as EXACT_LEVERS, RS_EARLY
from track_1_short.model.gpt import (
    ATTN_BANK_ORDER,
    FP8_EXACT_SCALE_CALLS,
    GPT,
    MLP_SLOT_OF_LAYER,
    NO_ATTN_LAYERS,
    NO_MLP_LAYERS,
    NUM_MLP_SLOTS,
    NUM_USED_MLP_SLOTS,
    PARALLEL_RANK,
)
from track_1_short.model.moe import (
    MOE_ANVIL_MARGIN,
    MOE_AUX,
    MOE_EXPERTS,
    MOE_HIDDEN,
    MOE_LAYERS,
    MOE_TOPK,
)
from track_1_short.model.prefix_prediction import build_prefix_table_bucket
from track_1_short.ngram_table import (
    MAX_CYCLE_STEPS,
    NGRAM_DIM,
    NGRAM_VOCAB_SIZE,
    NgramTable,
    is_update_step,
    ngram_row_ids,
)
from track_1_short.optim.anvil import ANVIL_MAPS, FROBENIUS_MARGIN
from track_1_short.perf.cuda_graphs.baked_addresses import assert_addresses_unchanged, baked_addresses
from track_1_short.perf.cuda_graphs.capture_plan import plan_warmup, step_graph_key
from track_1_short.perf.cuda_graphs.fp8_refresh_graphs import Fp8RefreshGraphs
from track_1_short.perf.cuda_graphs.optimizer_graphs import AnvilBankGraphs, assert_banks_alias_live_state
from track_1_short.perf.cuda_graphs.step_graphs import StepGraphs
from track_1_short.perf.deferred_gathers import DEFERRED_LABELS, DeferredGathers
from track_1_short.perf.kernels import cplm, mlp_g3, moe_mlp, sampled_head
from track_1_short.perf.kernels.cross_entropy import (
    CE_KERNEL_VOCAB_SIZE,
    ce_fwd_bwd_kernel,
    ce_fwd_bwd_lut_kernel,
    check_ce_lut_matches_plain,
)
from track_1_short.perf.kernels.mlp import prime_stage_cache
from track_1_short.perf.kernels.moe_mlp import prime_grouped_stage_cache
from track_1_short.perf.kernels.sampled_cross_entropy import SAMPLED_CE_KERNELS, SAMPLED_CE_LUT_KERNELS
from track_1_short.perf.pinned_batches import PinnedBatchStaging
from track_1_short.perf.row_prefetch import PrefetchStaging, RowPrefetch
from track_1_short.perf.value_embed_pull import ValueEmbedPull
from track_1_short.sampled_softmax import ALL_CANDIDATE_COUNTS, SampledSoftmax
from track_1_short.schedule import TrainingSchedule
from track_1_short.tail_average import TailAverages
from track_1_short.training import TrainingManager
from track_1_short import screening
import json
from pathlib import Path

# One compiled graph per (stage, sampled-softmax P, train/eval) combination: 6 train graphs (stages 0, 1, 3,
# 4 and stage 2 at two P values), the same 6 under no_grad (the step graphs' self-checks) and the eval
# graph of each validation's window configuration (only the final one in the record run).
dynamo.config.recompile_limit = 64
# Step lines in the timed loop (console and log): every Nth step, plus the last two (record #360).
PRINT_EVERY = 25


def train_step(training_manager, step_graphs, row_prefetch, sampled_softmax, batches, deferred_gathers,
               step: int, lm_head_f8_col, prefetch_next: bool):
    """One optimizer step on one microbatch: requantize for the previous update, forward/backward, update.

    The forward and backward are CUDA-graph replays of the compiled model's training loss
    (perf/cuda_graphs/step_graphs.py; the warmup's first visit of each configuration captures them).
    With `prefetch_next`, the next step's sampled-softmax candidates are built on the prep thread
    while this step's optimizer runs. The n-gram rows and value_embeds rows of the step's update cycle
    were pulled into the model's cache and replica at the previous table update; at an update step the
    next cycle's pulls run alongside (perf/row_prefetch.py). The optimizer leaves the bank gathers in
    flight; the next step waits them and refreshes the fp8 weight caches (perf/deferred_gathers.py).
    """
    # Peek, not take: the row pulls for this step's cycle read this batch too. Taken at the end.
    batch = batches.peek(step)
    # Lookahead batches may have been allocated on the side stream. Protect
    # their storage until this step's reads on the compute stream have retired.
    compute = torch.cuda.current_stream()
    for buf in (batch.inputs, batch.targets, batch.cum_seqlens, batch.ngram_ids):
        buf.record_stream(compute)
    ngram_table = row_prefetch.ngram
    from track_1_short.exact_levers import NGRAM_PRESCATTER
    assert NGRAM_PRESCATTER
    ngram_table.sign_pool = step_graphs.uncompiled_model.ngram_sign_pool
    ngram_table.norm_map = step_graphs.uncompiled_model.ng_norm_map
    ngram_table.current_inputs = batch.inputs
    ngram_slots = row_prefetch.forward_slots(step, batch.ngram_ids)
    # This step's sampled-softmax candidate set starts uploading on its copy stream first, so the copy
    # runs under the flush below (no-op on full-softmax steps).
    sampled_softmax.upload(step, batch.targets_cpu)
    # The last moment before the first reader of the banks: wait the previous step's gathers and
    # refresh the fp8 weights.
    deferred_gathers.flush()
    # Before the forward, after the lm_head fp8 refresh just above: the candidates' lm_head rows. None on
    # full-softmax steps.
    sampled_loss = sampled_softmax.gather(step, lm_head_f8_col)
    step_graphs.forward(step, batch, ngram_slots, training_manager.get_forward_args(sampled_loss))
    # Eager, between the two replays: the next cycle's row-id exchange hides under the backward.
    row_prefetch.after_forward(step)
    # EXACT_LEVERS=rsearly: the bank reduce-scatters go out the moment the backward replay is queued (optim/anvil.py).
    launch_reduces = functools.partial(training_manager.optimizer.launch_early_reduces,
                                       do_adam=training_manager.is_adam_step(step),
                                       table_event=row_prefetch.is_update(step)) if RS_EARLY else None
    # Non-update steps can scatter while the other optimizers run. Join the
    # side stream before the next replay can overwrite the graph's buffers.
    event = row_prefetch.is_update(step)
    side = ngram_table.side
    enabled = not event
    if enabled:
        def scatter(grad):
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                ngram_table.accumulate_grad(ngram_slots, grad)
            ngram_table.pending_side = True
    else:
        scatter = None
    ngram_grad = step_graphs.backward(launch_reduces, do_adam=training_manager.is_adam_step(step), scatter=scatter)
    if not enabled:
        ngram_table.accumulate_grad(ngram_slots, step_graphs.hold_ngram_grad(
            ngram_grad, pending=len(ngram_table.pending), event_this_step=event))
    sampled_softmax.mark_readers_done()
    # Lookahead reads only the CPU tensors here. Overlap the loader's pinned
    # H2Ds with the optimizer and join before the next batch can be consumed.
    with torch.cuda.stream(side):
        row_prefetch.post_prep(step)
        if prefetch_next:
            sampled_softmax.prefetch(step + 1, batches.peek(step + 1).targets_cpu)
    gathers = training_manager.step_optimizers(step, row_prefetch, DEFERRED_LABELS)
    # lm_head is Adam-updated, i.e. only on Adam steps, so its fp8 copies only change then.
    deferred_gathers.hand_over(gathers, refresh_lm=training_manager.is_adam_step(step))
    compute.wait_stream(side)
    ngram_table.pending_side = False
    batches.take(step)


def main():
    args = Hyperparameters()
    env = setup_distributed()
    if args.train_seed is not None:
        torch.manual_seed(args.train_seed)

    # Tokens per rank of the largest training batch, and of a validation batch.
    max_step_tokens = max(s.batch_size for s in TRAINING_STAGES) // env.world_size
    val_tokens_per_rank = args.val_batch_size // env.world_size
    # Pinned slots for every batch's H2D copies, training and validation (perf/pinned_batches.py), sized
    # for the largest batch per rank either reads.
    batch_tokens = [s.batch_size // env.world_size for s in TRAINING_STAGES] + [val_tokens_per_rank]
    batch_staging = PinnedBatchStaging(max(batch_tokens), max(map(cu_seqlens_rows, batch_tokens)), env.device)

    def train_loader(first_shard: FirstShardStart | None = None):
        return distributed_data_generator(
            args.train_files, TRAINING_STAGES[0].batch_size, TRAINING_STAGES[0].train_max_seq_len, batch_staging,
            first_shard=first_shard,
        )

    def val_loader():
        return distributed_data_generator(args.val_files, args.val_batch_size, -1, batch_staging, align_to_bos=False)

    training_schedule = TrainingSchedule(
        TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations, device=env.device,
        cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE, ws_post_yarn_ext=WS_POST_YARN_EXT,
    )

    print0, flush_log = start_run_log(env.master_process, args.run_id)
    log_environment(print0, code)
    flush_log()

    ########################################
    #          Model and optimizer         #
    ########################################
    model: nn.Module = GPT(
        vocab_size=50257,
        num_layers=11,
        num_heads=4,
        head_dim=128,
        model_dim=512,
        max_seq_len=val_tokens_per_rank,
        ngram_dim=NGRAM_DIM,
        world_size=env.world_size,
        rank=env.rank,
        device=env.device,
        ngram_cache_rows=2 * MAX_CYCLE_STEPS * max_step_tokens,
    ).cuda()
    assert model._moe_f8_col.stride() == (model._moe_f8_col.size(1) * model._moe_f8_col.size(2), 1, model._moe_f8_col.size(1)), \
        f"[moe] the column-major expert cache lost its layout in .cuda(): stride {model._moe_f8_col.stride()}"
    attn_widths = {layer: (model.attn_qk_dim(layer), model.attn_v_dim(layer)) for layer in ATTN_BANK_ORDER}
    print0(
        f"attention heads={model.num_heads} (qk, v) head widths by layer, in bank order={attn_widths} "
        f"seed={'random' if args.train_seed is None else args.train_seed} "
        f"steps={training_schedule.total_steps} stage boundaries={training_schedule.boundaries}"
    )
    model.cast_matrix_weights_bf16()
    # The effective configuration (everything but the step count and the seed is fixed in the code).
    print0(f"[config] paired-head reach by stage (tokens): {PAIRED_REACH_STAGES}", console=True)
    growth_steps = training_schedule.total_steps - args.num_scheduled_iterations - args.num_extension_iterations
    print0(f"[config] steps {args.num_scheduled_iterations} scheduled + {growth_steps} growth + "
           f"{args.num_extension_iterations} extension = {training_schedule.total_steps}; "
           f"seed {'random' if args.train_seed is None else args.train_seed}; train files {args.train_files}", console=True)
    print0(f"[config] MoE {MOE_EXPERTS} experts x h{MOE_HIDDEN}, top-{MOE_TOPK}, layers {MOE_LAYERS}, aux {MOE_AUX}; "
           f"ANVIL {len(ANVIL_MAPS)}-map cascade, expert-bank margin {MOE_ANVIL_MARGIN} (dense banks {FROBENIUS_MARGIN}); "
           f"skipped layers {sorted(NO_MLP_LAYERS)}, attention-less layers {sorted(NO_ATTN_LAYERS)}, no attention output gate; "
           f"n-gram table {NGRAM_VOCAB_SIZE} x {NGRAM_DIM} on normalized token ids (PR #375); "
           f"CPLM copy band {cplm.COPY_BLOCK} train / {model.copy_eval_block} val; canonical mask on", console=True)
    print0(f"[moe] moe_bank {tuple(model.moe_bank.shape)}; mlp_bank {tuple(model.mlp_bank.shape)}: slot by dense layer "
           f"{MLP_SLOT_OF_LAYER}, parallel residual rank {PARALLEL_RANK}, "
           f"{NUM_MLP_SLOTS - NUM_USED_MLP_SLOTS} frozen padding slots", console=True)
    for param in model.parameters():
        dist.broadcast(param.detach(), 0)
    dist.broadcast(model.ngram_sign_pool, 0)  # buffer, not in parameters()
    # The hashed n-gram table: 1/world_size of its rows on each rank, with its own sparse Adam. Not a
    # model parameter, so neither the broadcast above nor the state_dict below ever holds it.
    ngram_table = NgramTable(model.ngram_cache, max_step_tokens=max_step_tokens,
                             scheduled_iters=training_schedule.scheduled_iterations, total_steps=training_schedule.total_steps,
                             rank=env.rank, world_size=env.world_size, device=env.device, group=env.ngram_group)
    # The row prefetch's pinned upload rings and prep thread, allocated and started off the clock.
    prefetch_staging = PrefetchStaging(max_ngram_rows=2 * MAX_CYCLE_STEPS * max_step_tokens,
                                       max_value_embed_rows=model.value_embeds.shape[0], device=env.device)
    model.quantize_attn_fp8()
    model.quantize_mlp_fp8(refresh_lm=True)
    model.quantize_moe_full()  # MoE: every rank holds the whole bank here
    # The fused MLP kernel picks its pipeline depth by trial launch, which cannot run under compile.
    prime_stage_cache()
    # The grouped fp8 MoE kernels' num_stages, likewise before compile (g3_k: the grouped G3 kernel is compiled for
    # this K and compared with the Triton one; MOE_G3 stays on only if they agree).
    prime_grouped_stage_cache(MOE_EXPERTS, MOE_TOPK, g3_k=model.lm_head.in_features)
    print0(f"[exact-levers] EXACT_LEVERS={','.join(sorted(EXACT_LEVERS)) or 'none'}", console=True)
    # The kernels the record runs on. Each of them can fall back to a slower Triton path in silence (a missing Gluon, a
    # priming comparison that failed), so the run refuses to start without them.
    print0(f"[kernels] dense G3 (Gluon fused linear-relu-square) {mlp_g3._g3_ok[0]}, "
           f"G3 forward ping-pong {mlp_g3._G3_PP[0]}, grouped MoE G3 {moe_mlp.MOE_G3}, "
           f"CPLM LUT cross-entropy {cplm.CPLM_LUT}", console=True)
    assert mlp_g3._g3_ok[0], "[kernels] the dense G3 (Gluon) kernel is not active: priming fell back to Triton"
    assert mlp_g3._G3_PP[0] == 1, f"[kernels] the G3 forward ping-pong is not active (_G3_PP = {mlp_g3._G3_PP[0]})"
    assert moe_mlp.MOE_G3, "[kernels] the grouped MoE G3 kernel is not active: moe_g3 is missing or its priming comparison failed"
    assert cplm.CPLM_LUT, "[kernels] the CPLM LUT cross-entropy kernel is not active"

    # Early steps train on a sampled softmax (see track_1_short/sampled_softmax.py).
    sampled_softmax = SampledSoftmax(
        training_schedule, model.vocab_size, model_dim=model.lm_head.in_features, max_rows=max_step_tokens,
        rank=env.rank, world_size=env.world_size, device=env.device,
    )
    print0(f"sampled softmax: P by step change {[(s, sampled_softmax.counts[s]) for s in [0, *sampled_softmax.count_change_steps()]]}")
    sampled_head.init(env.device, env.rank)  # the sampled lm_head dW's counter, one per rank
    print0(f"[sampled-head] dW of the LM head sampled 1 row in {sampled_head.GROUP} (positive part) at >= "
           f"{sampled_head.MIN_ROWS} rows; negative part, <copy> and dX exact (PR #371/#382)", console=True)
    cplm.cplm_init(ALL_CANDIDATE_COUNTS)  # the CPLM CE kernels (full vocabulary + every candidate count): nvrtc, untimed
    assert set(cplm.CPLM_CE_KERNELS) == set(cplm.CPLM_LUT_KERNELS) == {CE_KERNEL_VOCAB_SIZE, *ALL_CANDIDATE_COUNTS}
    assert cplm.check_stratified_cplm_lut_matches_torch(), "[kernels] stratified CPLM LUT CE kernel failed startup verification"
    # Untimed, a few milliseconds: the 256-entry-table CE kernels must reproduce the plain kernels byte for byte (losses
    # and e5m2 gradients), at the full width and at every sampled-softmax width.
    assert check_ce_lut_matches_plain(ce_fwd_bwd_lut_kernel, ce_fwd_bwd_kernel, CE_KERNEL_VOCAB_SIZE),         "[kernels] the LUT cross-entropy kernel differs from the plain one at the full vocabulary"
    for p in ALL_CANDIDATE_COUNTS:
        assert check_ce_lut_matches_plain(SAMPLED_CE_LUT_KERNELS[p], SAMPLED_CE_KERNELS[p], p),             f"[kernels] the LUT cross-entropy kernel differs from the plain one at width {p}"
    print0(f"[cplm] copy-sink pointer mixture, d=128 qk-normed, band {cplm.COPY_BLOCK} train / "
           f"{model.copy_eval_block} val; steps {training_schedule.total_steps}; CE kernels {sorted(cplm.CPLM_CE_KERNELS)}; "
           f"LUT == plain CE kernels byte for byte", console=True)

    uncompiled_model = model  # the CUDA-graph owners read and set attributes on the module itself
    model: nn.Module = torch.compile(model, dynamic=False, fullgraph=True)
    # The ANVIL bank updates run through their CUDA graphs once captured (eagerly before); so does the
    # experts' fp8 publication that follows moe_bank's update (Fp8RefreshGraphs.publish_moe).
    optimizer_graphs = AnvilBankGraphs(env.device)
    fp8_refresh = Fp8RefreshGraphs(uncompiled_model)
    training_manager = TrainingManager(model, training_schedule, bank_update=optimizer_graphs.update,
                                       moe_publish=fp8_refresh.publish_moe, late_group=env.ngram_group)
    # value_embeds' gradient buffer, row-sparse update and replica pulls, on the n-gram table's cycles.
    value_embed_pull = ValueEmbedPull(model.value_embeds, model.vocab_size, training_manager.optimizer,
                                      rank=env.rank, world_size=env.world_size, device=env.device)


    # CUDA graphs (track_1_short/perf/cuda_graphs/): the training step's forward and backward per
    # configuration, the ANVIL bank updates, and the fp8 weight refresh. All are captured in the warmup
    # below and only replayed on the clock.
    step_keys = [step_graph_key(training_schedule, sampled_softmax.counts, s, env.world_size)
                 for s in range(training_schedule.total_steps)]
    step_graphs = StepGraphs(model, training_manager.optimizer, step_keys, ngram_table, value_embed_pull,
                             max_step_tokens, env.device)
    deferred_gathers = DeferredGathers(value_embed_pull, fp8_refresh)

    ########################################
    #            Warmup kernels            #
    ########################################
    print0("Compiling model, warming up kernels and capturing CUDA graphs (~7 minutes on first execution)", console=True)
    # Warmup the training kernels, then re-initialize the state so we aren't cheating. The n-gram
    # table (16 GB per rank) is not copied: it starts at zero, so ngram_table.reset() restores it.
    initial_state = dict(model=copy.deepcopy(model.state_dict()),
                         optimizer=training_manager.get_state())  # save the initial state

    # Each stage start and each sampled-softmax count change begins a new compiled graph.
    transition_steps = sorted(set(training_manager.get_transition_steps()) | set(sampled_softmax.count_change_steps()))
    # first and last pair of steps in each transition, plus the first Adam steps after the embed split
    # (a new optimizer path for embed)
    split_step = training_schedule.split_step
    compile_steps = sorted({0, 1} | {s + offset for s in transition_steps for offset in [-2, -1, 0, 1] if s + offset >= 2}
                           | {split_step + offset for offset in [1, 2, 3] if split_step + offset < training_schedule.total_steps})
    # Plus the visits the graph captures and their self-checks need (perf/cuda_graphs/capture_plan.py).
    capture_plan = plan_warmup(compile_steps, step_keys, training_manager.is_adam_step, FP8_EXACT_SCALE_CALLS)
    warmup_steps = capture_plan.steps
    assert split_step in warmup_steps, "the embed split must happen during warmup for the steps after it to be warm"
    sampled_softmax.assert_warmup_covers(warmup_steps)
    print0(f"Sampling steps {warmup_steps} for warmup; {len(capture_plan.visits)} step-graph configurations "
           f"(warmup visits {sorted(capture_plan.visits.values())}); optimizer graphs captured at step "
           f"{warmup_steps[capture_plan.optimizer_capture_at]}, fp8 refresh graphs at step "
           f"{warmup_steps[capture_plan.fp8_capture_at]}", console=True)
    warmup_batches = ScheduledBatches(train_loader(), training_schedule, steps=warmup_steps)
    # The warmup runs the same row prefetch over its (non-consecutive) steps. The tables update on
    # every Adam step there, so every warmup cycle fits the cache; the cadence only changes scalars.
    warmup_prefetch = RowPrefetch(ngram_table, value_embed_pull, warmup_batches, warmup_steps,
                                  training_manager.is_adam_step, prefetch_staging)
    from track_1_short.exact_levers import NGRAM_PRESCATTER
    assert NGRAM_PRESCATTER
    ngram_table.side = torch.cuda.Stream()
    ngram_table.pending_side = False
    for position, step in enumerate(warmup_steps):
        training_manager.advance_schedule(step)
        deferred_gathers.flush()
        # The tail captures, between steps with nothing in flight (see capture_plan.py for the positions).
        if position == capture_plan.optimizer_capture_at:
            optimizer_graphs.capture([training_manager.optimizer.banks[label] for label in training_manager.work_order
                                      if label in training_manager.optimizer.banks])
        if position == capture_plan.fp8_capture_at:
            fp8_refresh.capture()
        # Warmup steps are not consecutive, so no sampled-softmax build is prefetched.
        train_step(training_manager, step_graphs, warmup_prefetch, sampled_softmax, warmup_batches, deferred_gathers,
                   step, uncompiled_model.lm_head_f8_col, prefetch_next=False)
    print0("Resetting Model", console=True)
    deferred_gathers.flush_final()  # the reset below requantizes from the restored weights
    warmup_prefetch.close()
    # From here a missing or unchecked graph is fatal: the timed run never captures and never falls back
    # to eager (except the fp8 refresh's exact-scale bootstrap, which the graphs never cover).
    step_graphs.seal()
    optimizer_graphs.seal()
    fp8_refresh.seal()
    torch.cuda.synchronize()
    del warmup_batches, warmup_prefetch
    initial_state["model"] = {k:v.detach().to("cpu",copy=True) for k,v in initial_state["model"].items()}
    for saved in initial_state["optimizer"]["param_states"].values():
        for k,v in list(saved.items()):
            if isinstance(v,torch.Tensor):saved[k]=v.detach().to("cpu",copy=True)
    cpu_rng=torch.get_rng_state()
    cuda_rng=torch.cuda.get_rng_state()
    settings=json.loads(os.environ["SCREEN_SETTINGS"])
    study=Path(os.environ["TRACK1_OUTPUT_DIR"]).resolve()
    for rates in settings:
        if not screening.should_run_trial(study, env.device):
            break
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng)
        print0("SCREEN_BEGIN "+json.dumps(rates),console=True)
        # Every address a graph baked, before the reset: the reset must restore state in place.
        addresses = baked_addresses(uncompiled_model, training_manager.optimizer, step_graphs)
        tail_averages = TailAverages(training_manager.optimizer, env.rank, value_embed_updates=is_update_step,
                                     total_steps=training_schedule.total_steps)
        uncompiled_model.canon_mask.zero_()
        model.zero_grad(set_to_none=True)
        model.load_state_dict(initial_state["model"])
        _run_seed = int(rates["seed"]) if "seed" in rates else args.train_seed
        if "seed" in rates and _run_seed != args.train_seed:
            torch.manual_seed(_run_seed)
            _tmp = GPT(
                vocab_size=50257, num_layers=11, num_heads=4, head_dim=128, model_dim=512,
                max_seq_len=128, ngram_dim=NGRAM_DIM, world_size=env.world_size, rank=env.rank,
                device=env.device,
            )
            _tmp.cast_matrix_weights_bf16()
            with torch.no_grad():
                _tp = dict(_tmp.named_parameters())
                for _k, _p in uncompiled_model.named_parameters():
                    if _k in _tp:
                        _p.copy_(_tp[_k].to(_p.dtype))
                uncompiled_model.ngram_sign_pool.copy_(_tmp.ngram_sign_pool)
            dist.broadcast(uncompiled_model.ngram_sign_pool, src=0)
            del _tmp, _tp
        training_manager.reset(initial_state["optimizer"])
        screening.apply_rates(training_manager, rates, study)
        ngram_table.reset()  # the shard, its Adam state, the live cycle and any unapplied gradient
        value_embed_pull.reset()  # the live cycle and any unapplied gradient; the replica was restored above
        sampled_softmax.reset()
        # The FP8 scales are not in the state_dict: restart them from the restored weights.
        model.rearm_fp8_bootstrap()
        model.quantize_attn_fp8()
        model.quantize_mlp_fp8(refresh_lm=True)
        model.quantize_moe_full()  # MoE: the whole bank from the restored weights, exact scales
        model.train()
        # Replay safety: nothing a graph baked moved, and the optimizer banks still alias the live state.
        assert_addresses_unchanged(addresses, baked_addresses(uncompiled_model, training_manager.optimizer, step_graphs))
        assert_banks_alias_live_state(training_manager.optimizer)
        del addresses
        print0(f"CUDA graphs sealed: {2 * len(step_graphs.captured)} step, {len(optimizer_graphs.graphs)} optimizer, "
               f"{len(fp8_refresh.captured)} fp8 refresh; addresses unchanged across the reset", console=True)

        ########################################
        #        Training and validation       #
        ########################################
        first_shard = FirstShardStart(args.train_files)
        batches = ScheduledBatches(train_loader(first_shard), training_schedule, steps=range(training_schedule.total_steps))
        row_prefetch = RowPrefetch(ngram_table, value_embed_pull, batches, range(training_schedule.total_steps),
                                   is_update_step, prefetch_staging)

        # The canonical mask is only needed by the final validation, so every rank builds it in a child
        # process while we train, and model.canon_mask stays all-zero == no masking until then, which
        # is what the intermediate validations run with. Only the buffer is allocated here; the build
        # is started below the clock, so its whole cost -- not just its use -- lands in the timed region.
        canon_mask_builder = BackgroundCanonicalMask(model.vocab_size, owner=(env.rank == 0), print0=print0,
                                                     broadcast_from_owner=True)
        # upload the mask after the last intermediate validation
        canon_upload_from = max((s for s in range(training_schedule.total_steps) if s % args.val_loss_every == 0),
                                default=0) if args.val_loss_every > 0 else 0

        # the final validation's batches, prepared on the host from mid-run
        val_prefetch = ValPrefetch(args.val_files, args.val_batch_size, args.val_tokens, env.device)
        val_prefetch_at = training_schedule.total_steps // 2

        # No cyclic GC inside the timed loop: a multi-ms generation-2 pause on one rank stalls every rank at
        # the next collective. What survives until now is frozen out of all future scans; the garbage the
        # loop makes is collected at each validation, with the clock stopped (record #360).
        gc.collect()
        gc.freeze()
        gc.disable()

        # From here a window change rebuilds only the rotary rows a training step reads; each validation
        # completes the tables first (model/attention.py Yarn; record #360). Warmup rebuilt them whole.
        uncompiled_model.limit_yarn_rebuild(max_step_tokens)

        training_time_ms = 0
        # Start the clock on every rank at once (PRs #390/#391): without this barrier the ranks reach the
        # clock at different times and a rank's clock would run while it waits for another rank's pre-clock work.
        barrier_start = time.perf_counter()
        dist.barrier()
        print0(f"[barrier] rank 0 waited {1000 * (time.perf_counter() - barrier_start):.1f} ms before the clock start", console=True)
        # start the clock
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        first_shard.start()
        canon_mask_builder.start()
        # Prefix-token table build, inside the timed region. The tokenizer was loaded at import
        # (get_encoding is cached in tiktoken's registry), so this pays only the table construction,
        # split across ranks: each builds one token bucket and the max over ranks is the whole table.
        # In-place copy and reduce keep the buffer's tensor identity, which the compiled graph holds.
        model.prefix_table.copy_(build_prefix_table_bucket(model.vocab_size, bucket=env.rank, num_buckets=env.world_size))
        dist.all_reduce(model.prefix_table, op=dist.ReduceOp.MAX)
        # The candidate build maps prefix targets on the host.
        sampled_softmax.set_prefix_table(model.prefix_table.cpu().numpy())
        # begin training
        for step in range(training_schedule.total_steps + 1):
            last_step = (step == training_schedule.total_steps)
            training_manager.advance_schedule(step)
            # --------------- VALIDATION SECTION -----------------
            if last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0):
                # The deferred gathers land first: validation reads the banks and, at the last step, ships
                # into them.
                ship_works = []
                if last_step:
                    val_batches = val_prefetch.batches()
                    # The final fp8 refresh is skipped, not moved off the clock: its one consumer is a
                    # training forward, and the run ends after this validation.
                    deferred_gathers.flush_final()
                    training_manager.apply_final_ws_ext()
                    # Overlap sharded tail-average all-gathers with canonical mask broadcast and val n-gram pulls (PR #415).
                    ship_works = tail_averages.ship(async_gather=True)
                    canon_mask_builder.wait()
                    canon_mask_builder.collect(model.canon_mask)
                else:
                    deferred_gathers.flush()
                    training_manager.optimizer.land_bf16_replicas()  # MoE: the validation reads the bf16 experts
                    # On the clock: only the live cycle's rows of each value_embeds replica are current, and
                    # validation reads every token (perf/value_embed_pull.py).
                    value_embed_pull.gather_replica()
                uncompiled_model.complete_yarn_tables()
                # On the clock (record #360): the table has no replica, so reading the val batches and pulling
                # their n-gram rows is part of the run's cost. The cache holds one batch, so the untimed loop
                # below lands each batch's rows again (same routes, no new exchange) right before its forward.
                assert args.val_tokens % args.val_batch_size == 0
                val_steps = args.val_tokens // args.val_batch_size
                if not last_step:
                    val_loader_iter = val_loader()
                    val_batches = [next(val_loader_iter) for _ in range(val_steps)]
                    del val_loader_iter
                assert len(val_batches) == val_steps
                val_pulls = ngram_table.eval_pulls([batch.ngram_ids for batch in val_batches])
                for pull in val_pulls:
                    ngram_table.land(pull)
                for w in ship_works:
                    w.wait()
                if last_step:
                    canon_mask_builder.wait_broadcast()
                # stop the clock
                torch.cuda.synchronize()
                training_time_ms += 1000 * (time.perf_counter() - t0)
                if last_step:
                    canon_mask_builder.release(model.canon_mask)
                model.eval()
                val_loss = 0
                uncompiled_model.cplm_diag.zero_()
                with torch.no_grad():
                    for batch, pull in zip(val_batches, val_pulls):
                        ngram_table.land(pull)
                        val_loss += model(batch.inputs, batch.targets, batch.cum_seqlens, ngram_table.slots(pull, batch.ngram_ids),
                                          training_manager.get_forward_args()).mean()
                val_loss /= val_steps
                del val_batches, val_pulls
                dist.reduce(val_loss, 0, op=dist.ReduceOp.AVG)
                print0(f"step:{step}/{training_schedule.total_steps} val_loss:{val_loss:.7f} train_time:{training_time_ms:.0f}ms step_avg:{training_time_ms/max(step, 1):.2f}ms", console=True)
                # CPLM diagnostics (token-averaged over all ranks)
                diag = uncompiled_model.cplm_diag.clone()
                dist.all_reduce(diag)
                n_tokens = diag[0].clamp_min(1)
                print0(f"step:{step} cplm_diag nll:{diag[1]/n_tokens:.4f} lm_nll:{diag[2]/n_tokens:.4f} "
                       f"alpha:{diag[3]/n_tokens:.4f} a_sink:{diag[4]/n_tokens:.4f} copy_share:{diag[5]/n_tokens:.4f}", console=True)
                # The clock is stopped: flush the log and collect the loop's garbage here.
                flush_log()
                gc.collect()
                model.train()
                # start the clock again
                torch.cuda.synchronize()
                t0 = time.perf_counter()

            if last_step:
                training_manager.optimizer.monitor.save()
                # The checkpoint has no n-gram table: it is sharded across ranks and this saves rank 0 only.
                if env.master_process and args.save_checkpoint:
                    log = dict(step=step, code=code, model=model.state_dict(), optimizer=training_manager.get_state())
                    os.makedirs(f"logs/{args.run_id}", exist_ok=True)
                    torch.save(log, f"logs/{args.run_id}/state_step{step:06d}.pt")
                # the last step only has the validation loop, so break to avoid training
                break

            training_manager.optimizer.monitor.step=step
            # --------------- TRAINING SECTION -----------------
            train_step(training_manager, step_graphs, row_prefetch, sampled_softmax, batches, deferred_gathers,
                       step, uncompiled_model.lm_head_f8_col, prefetch_next=step + 1 < training_schedule.total_steps)
            tail_averages.tick(step)
            if step >= canon_upload_from:
                canon_mask_builder.poll_upload(model.canon_mask)
            if step == val_prefetch_at:
                val_prefetch.start()

            # logging, thinned to every PRINT_EVERY steps and the last two
            if (step + 1) % PRINT_EVERY == 0 or step + 1 >= training_schedule.total_steps - 1:
                approx_training_time_ms = training_time_ms + 1000 * (time.perf_counter() - t0)
                print0(f"step:{step+1}/{training_schedule.total_steps} train_time:{approx_training_time_ms:.0f}ms step_avg:{approx_training_time_ms/(step + 1):.2f}ms", console=True)

        gc.enable()
        gc.unfreeze()
        row_prefetch.close()
        if env.master_process:
            screening.record(study, os.environ["SCREEN_SERIES"], rates, _run_seed,
                             training_schedule, float(val_loss), training_time_ms)
        dist.barrier()
        del tail_averages, batches, row_prefetch, canon_mask_builder, val_prefetch
        gc.collect()
    gc.enable()
    if args.run_evals:
        model.eval()
        from evals import hellaswag

        def ngram_cache_slots(inputs):
            """hellaswag's get_bigram_hash hook: pulls the tokens' n-gram rows into the model's cache and
            returns their cache slots, which the forward takes as bigram_input_seq. A collective: every
            rank must score the same number of sequences."""
            return ngram_table.load_eval_batch(ngram_row_ids(inputs).to(env.device))

        hellaswag.evaluate(model=model, schedule_cfg=training_manager.get_forward_args(),
                           seq_len=val_tokens_per_rank, get_bigram_hash=ngram_cache_slots, print0=print0)

    print0(f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
           f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB", console=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
