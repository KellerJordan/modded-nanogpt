"""Run configuration: hyperparameters and the training-stage table.

The run's own environment variables (DATA_PATH, NUM_SCHEDULED_ITERATIONS, TRAIN_SEED) are read here.
The others: torchrun's RANK / LOCAL_RANK / WORLD_SIZE (distributed.py; train_gpt.py also reads
LOCAL_RANK), PYTORCH_ALLOC_CONF (set by train_gpt.py), and CUDA_HOME (perf/kernels/cross_entropy.py,
for the CE kernel's CUDA headers).

Provenance: the five-stage table (batch taper, batch-8 extension, seq 3072 under a 2560 attention
cap, 52 growth steps) is record #360's.
"""
import os
import uuid
from dataclasses import dataclass

@dataclass(slots=True)
class Hyperparameters:
    # data
    data_path = os.environ.get("DATA_PATH", ".")
    train_files: str = os.path.join(data_path, "data/fineweb10B/fineweb_train_*.bin") # input .bin to train on
    val_files: str = os.path.join(data_path, "data/fineweb10B/fineweb_val_*.bin") # input .bin to eval validation loss on
    val_tokens: int = 10485760 # how many tokens of validation data? it's important to keep this fixed for consistent comparisons
    # batch sizes
    val_batch_size: int = 4 * 64 * 1024 * 8
    # schedule: the base step count of the main stages (SCHEDULE_GROWTH_STEPS are added on top), then
    # the extension stage. The override is for step-count sweeps (the sweeps of record #360).
    # 981 scheduled + SCHEDULE_GROWTH_STEPS (48) + num_extension_iterations (20) = 1049 steps in all.
    num_scheduled_iterations: int = int(os.environ.get("NUM_SCHEDULED_ITERATIONS", "981"))
    num_extension_iterations: int = 20
    # evaluation and logging
    run_id: str = f"{uuid.uuid4()}"
    # Every how many steps to evaluate val loss; 0 = only at the end (record #360: each intermediate
    # validation is on the clock -- the val reads and n-gram pulls, the value_embeds gather, the drained
    # CUDA-graph run-ahead and the cycle re-land after it cost ~0.2-0.5 s over a run at 250).
    val_loss_every: int = 0
    save_checkpoint: bool = False
    run_evals: bool = False  # run additional evaluations after training is completed
    # reproducibility: unset means a random init; any integer (0 included) seeds it
    train_seed: int | None = int(os.environ["TRAIN_SEED"]) if "TRAIN_SEED" in os.environ else None

@dataclass(slots=True)
class TrainingStage:
    lr_mul: float
    batch_size: int
    window_sizes: tuple[int, int]  # (short, long) in block units
    mtp_weights_start: list[float]
    mtp_weights_end: list[float]
    train_max_seq_len: int  # documents are cut to this many tokens
    # Prefix-token-prediction loss weight, stepped: the stage's steps split into equal parts, one weight each.
    prefix_weights: tuple[float, ...]
    duration: float | None = None  # fraction of num_scheduled_iterations; None for the extension stage
    # Truncated attention backward (PR #371): short layers' backward window in blocks; None = exact.
    bwd_window_short: int | None = None


def short_bwd_window_tokens(stage: TrainingStage, ws_short: int | None = None) -> int:
    """Short layers' backward window. ws_short is the live short window in blocks (the window schedule's);
    the stage's truncated window applies when it is the smaller of the two."""
    if ws_short is None:
        ws_short = stage.window_sizes[0]
    if stage.bwd_window_short is not None:
        assert stage.bwd_window_short >= 1, stage
        ws_short = min(ws_short, stage.bwd_window_short)
    return ws_short * BLOCK_SIZE


# Stage lengths as fractions of num_scheduled_iterations (normalized to sum to 1). The last entry is
# the batch-24 stage plus the batch-20 taper, which takes TAPER_DURATION of it.
STAGE_DURATIONS = [0.2854, 0.3209, 0.3931]
STAGE_DURATIONS = [d / sum(STAGE_DURATIONS) for d in STAGE_DURATIONS]
TAPER_DURATION = 0.025
# Record #360 grew its run by 52 steps without re-deriving the fractions: the extra steps all go to
# the batch-24 stage (index 2), which keeps every later boundary's Adam-step (odd/even) parity.
# Trimmed by 4 steps (52 -> 48, 1049 total, preserving mod-4 parity) with centered mask-aware SSMax.
# Trimmed by 24 more (48 -> 24, 1499 total on the 1455-step schedule, same mod-4 parity) with WINDOW_SCHEDULE below,
# the hit-scaled sparse Adam and the paired-head reach cap.
SCHEDULE_GROWTH_STEPS = 24
SCHEDULE_GROWTH_STAGE = 2
# The CPLM <copy> gate (perf/kernels/cplm.py) is the vocabulary's first padding row, so lm_head needs no new row;
# the sampled softmax always keeps it in its candidate set (sampled_softmax.py).
COPY_TOKEN_ID = 50257
# Attention window sizes are counted in blocks of this many tokens (record #360).
BLOCK_SIZE = 128
# Documents may run to 3072 tokens in the last stages, but attention segments are cut at this many
# tokens (the loader adds segment boundaries; the token stream is untouched). A whole number of blocks.
VIRTUAL_SEQ_CAP = 2560
TAPER_BATCH_UNITS = int(os.environ.get("TAPER_BATCH_UNITS", "16"))
MLP_TANGENT_GAIN = float(os.environ.get("MLP_TANGENT_GAIN", "-0.5"))
# The lr decays linearly to its floor over the last LR_COOLDOWN_FRAC of the main stages (record #360).
LR_COOLDOWN_FRAC = 0.80
# embed unties from lm_head at the start of this stage, the extension stage (record #360).
SPLIT_EMBED_STAGE = 4
# The final validation extends the long attention window to this many blocks (record #360).
# Training ends at 20 blocks (WINDOW_SCHEDULE; a training segment is at most VIRTUAL_SEQ_CAP = 20 blocks). At validation,
# 24 to 32 blocks measured about 0.5 millinats lower than 20 on the same trained weights.
WS_POST_YARN_EXT = 28

# window_sizes are in units of BLOCK_SIZE tokens.
TRAINING_STAGES = [
    TrainingStage(duration=STAGE_DURATIONS[0], train_max_seq_len=896, batch_size=8 * 2048 * 8, window_sizes=(1, 3), lr_mul=1.0,
                  mtp_weights_start=[1.0, 0.5, 0.25], mtp_weights_end=[1.0, 0.5, 0.0], prefix_weights=(0.25,)),
    TrainingStage(duration=STAGE_DURATIONS[1], train_max_seq_len=2048, batch_size=16 * 2048 * 8, window_sizes=(3, 7), lr_mul=1.52,  # (16/8)**0.6
                  bwd_window_short=2,  # 384 -> 256 tokens
                  mtp_weights_start=[1.0, 0.5], mtp_weights_end=[1.0, 0.0], prefix_weights=(0.20, 0.15, 0.10, 0.05)),
    TrainingStage(duration=STAGE_DURATIONS[2] - TAPER_DURATION, train_max_seq_len=3072, batch_size=24 * 2048 * 8, window_sizes=(5, 11), lr_mul=1.73,  # (24/8)**0.5
                  bwd_window_short=3,  # 640 -> 384 tokens
                  mtp_weights_start=[1.0], mtp_weights_end=[1.0], prefix_weights=(0.0,)),
    # terminal batch taper: 24 -> 20, lr_mul scaled by sqrt(20/24)
    TrainingStage(duration=TAPER_DURATION, train_max_seq_len=3072, batch_size=TAPER_BATCH_UNITS * 2048 * 8, window_sizes=(5, 11),
                  lr_mul=1.73 * (TAPER_BATCH_UNITS / 24) ** 0.5,
                  mtp_weights_start=[1.0], mtp_weights_end=[1.0], prefix_weights=(0.0,)),
    # extension stage at batch 8: wall-matched, ~18 steps at batch 8 cost what 7 do at batch 24
    TrainingStage(train_max_seq_len=3072, batch_size=8 * 2048 * 8, window_sizes=(6, 13), lr_mul=1.0,  # lr_mul is not used (lr sits at the floor)
                  mtp_weights_start=[1.0], mtp_weights_end=[1.0], prefix_weights=(0.0,)),
]
# Paired heads interleave two positions per token. Only their attention window is capped.
PAIRED_REACH_STAGES = (64, 64, 64, 128, 128)
assert len(PAIRED_REACH_STAGES) == len(TRAINING_STAGES)


def paired_window_tokens(stage: TrainingStage, ws_short: int) -> int:
    reach = PAIRED_REACH_STAGES[TRAINING_STAGES.index(stage)]
    return min(ws_short * BLOCK_SIZE, 2 * reach)


# Attention-window schedule, decoupled from the stage table above (whose window_sizes it replaces):
# (start as a fraction of the total steps, ws_short, ws_long) in BLOCK_SIZE units. ws_long comes from
# the compute-optimal sequence-length rule (see the record README); ws_short = min(6, round(0.46 ws_long)).
# A window change must grow ws_long (YaRN rescales there). None keeps each stage's own window_sizes.
WINDOW_SCHEDULE = [
    (0.0,    1, 3),
    (0.268,  2, 4),
    (0.4338, 2, 5),
    (0.6189, 3, 7),
    (0.7596, 4, 9),
    (0.8015, 6, 13),  # intermediate ramp: a direct 9 -> 20 jump diverged
    (0.8191, 6, 20),  # train the last ~18% at the full training window (VIRTUAL_SEQ_CAP)
]
assert VIRTUAL_SEQ_CAP % BLOCK_SIZE == 0
assert any(s.train_max_seq_len > VIRTUAL_SEQ_CAP for s in TRAINING_STAGES), "VIRTUAL_SEQ_CAP would be inert"
