"""Statistics of a run pool: this branch's logs in this_pr/, record #92's same-node logs in baseline/.

    pip install scipy
    python records/track_1_short/2026-12-06_PairedWindowScheduleOn92/pool_statistics.py

Every log in the two folders counts; none is dropped. Prints, per pool, the mean and sample std of the
final validation loss and of the training time; for the candidate the one-sided p-value that its mean
loss is < 3.28 (rule 2 needs p < 0.01); and the time difference to the baseline with a one-sided Welch
test that the candidate is faster (rule 4). Each log must be an 8xH100 run of all 1194 steps on torch
2.10.0+cu128; a candidate log must carry the printed PAIRED_REACH_STAGES=64,64,64,128,128 proof line (rank 0), a baseline
log must not carry any PAIRED_REACH_STAGES line.
"""
import math
import re
from pathlib import Path

ROOT = Path(__file__).parent
GATE = 3.28
EXPECTED_STEPS = 1194
FINAL_RE = re.compile(r"step:(?P<steps>\d+)/(?P=steps) val_loss:(?P<loss>[0-9.]+) train_time:(?P<time_ms>\d+)ms")
# The printed lines, not the source code the log starts with (the source spells them as f-strings).
REACH_ON = re.compile(r"^PAIRED_REACH_STAGES=64,64,64,128,128 paired_reach stages=64,64,64,128,128 val=128 "
                      r"record=64,192,320,320,384 "
                      r"layers=0,2,5$", re.M)
REACH_ANY = re.compile(r"^PAIRED_REACH_STAGES=[\d,]+ paired_reach", re.M)
STACK = "Running PyTorch 2.10.0+cu128"


def mean(values):
    return sum(values) / len(values)


def sample_std(values):
    center = mean(values)
    return math.sqrt(sum((value - center) ** 2 for value in values) / (len(values) - 1))


def parse_run(path, capped):
    """(val_loss, seconds, note) of one log; asserts it belongs to the pool."""
    text = path.read_text(errors="replace")
    finals = list(FINAL_RE.finditer(text))
    assert len(finals) == 1, f"{path}: expected one final validation line, found {len(finals)}"
    final = finals[0]
    assert int(final["steps"]) == EXPECTED_STEPS, f"{path}: {final['steps']} steps"
    assert text.count("H100") >= 8, f"{path}: not an 8xH100 log"
    assert STACK in text, f"{path}: not the pinned torch build"
    note = ""
    if capped:
        assert REACH_ON.search(text), f"{path}: no 'PAIRED_REACH_STAGES=64,64,64,128,128 ...' line: not a schedule run"
        assert len(REACH_ANY.findall(text)) == 1, f"{path}: expected one PAIRED_REACH_STAGES line"
    else:
        assert not REACH_ANY.search(text), f"{path}: a PAIRED_REACH_STAGES run in the baseline pool"
    return float(final["loss"]), int(final["time_ms"]) / 1000, note


def pool(name, capped):
    paths = sorted((ROOT / name).glob("*.txt"))
    assert len(paths) >= 2, f"{name}/: at least two run logs are needed, found {len(paths)}"
    runs = [parse_run(path, capped) for path in paths]
    for path, (loss, seconds, note) in zip(paths, runs):
        print(f"  {name}/{path.name}: val_loss={loss:.4f} train_time={seconds:.3f}s{note}")
    losses, times = [run[0] for run in runs], [run[1] for run in runs]
    print(f"{name}: runs={len(runs)} val_loss={mean(losses):.6f} +/- {sample_std(losses):.6f} "
          f"train_time={mean(times):.3f} +/- {sample_std(times):.3f} s")
    return losses, times


def main():
    from scipy.stats import ttest_1samp, ttest_ind

    candidate_losses, candidate_times = pool("this_pr", capped=True)
    baseline_losses, baseline_times = pool("baseline", capped=False)
    gate = ttest_1samp(candidate_losses, GATE, alternative="less")
    faster = ttest_ind(candidate_times, baseline_times, equal_var=False, alternative="less")
    saved = mean(baseline_times) - mean(candidate_times)
    print(f"rule 2: candidate mean val_loss < {GATE}: t={gate.statistic:.3f} one-sided p={gate.pvalue:.3e} "
          f"({'PASS' if gate.pvalue < 0.01 else 'NOT YET'}: needs p < 0.01)")
    print(f"rule 4: candidate faster than the same-node record #92 by {saved:.3f} s "
          f"({100 * saved / mean(baseline_times):.2f}%), one-sided Welch p={faster.pvalue:.3e}")
    print(f"loss change vs record #92: {1000 * (mean(candidate_losses) - mean(baseline_losses)):+.2f} millinats")


if __name__ == "__main__":
    main()
