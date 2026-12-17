# Recomputes every number in README.md from code_logs/ and redraws both figures:  python3 analyze.py
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
LINE = re.compile(r"step:(\d+)/\d+ val_loss:[\d.]+ val_ema_loss:([\d.]+)")
NAME = re.compile(r"s(025|05|1|2)_m(05|07|10|14)_seed(\d+)")
BATCH = {"025": 0.25, "05": 0.5, "1": 1.0, "2": 2.0}
LR = {"05": 0.5, "07": 0.7, "10": 1.0, "14": 1.4}
TARGET, CLAIM_STEP, TOKENS = 3.28, 2430, 524288
PAIRED_SEED = 5001  # the seed every (batch, lr) cell has, so lr comparisons share their data order and init
Curve = dict[int, float]
Runs = dict[tuple[float, float], dict[int, Curve]]


def load(folder: Path) -> Runs:
    runs = defaultdict(dict)
    for path in sorted(folder.glob("*.txt")):
        s, m, seed = NAME.match(path.name).groups()
        runs[BATCH[s], LR[m]][int(seed)] = {int(step): float(x) for step, x in LINE.findall(path.read_text())}
    return runs


def average(curves: dict[int, Curve]) -> Curve:
    shared = sorted(set.intersection(*map(set, curves.values())))
    return {step: mean(c[step] for c in curves.values()) for step in shared}


def first_at_target(curve: Curve) -> int | None:
    return next((step for step, loss in sorted(curve.items()) if loss <= TARGET), None)


def step_at_loss(curve: Curve, loss: float) -> float | None:
    """Step where the curve first comes down to this loss, linear between evals."""
    points = sorted(curve.items())
    for (s0, l0), (s1, l1) in zip(points, points[1:], strict=False):
        if l1 <= loss < l0:
            return s0 + (l0 - loss) / (l0 - l1) * (s1 - s0)
    return None


def lead(early: Curve, late: Curve) -> Curve:
    """Loss of the first run minus loss of the second where both were evaluated; negative while the first leads."""
    return {step: early[step] - late[step] for step in sorted(early.keys() & late.keys())}


def overtaken_at(early: Curve, late: Curve) -> float | None:
    """Step where the first run loses its lead for good, linear between evals."""
    points = list(lead(early, late).items())
    for (s0, g0), (s1, g1) in reversed(list(zip(points, points[1:], strict=False))):
        if g0 < 0 <= g1:
            return s0 + g0 / (g0 - g1) * (s1 - s0)
    return None


def critical_batch(batch: float, ratio: float) -> float:
    """B_crit in units of the benchmark batch, from S = S_min (1 + B_crit / B) and the step ratio S(batch) / S(1)."""
    return (1 - ratio) / (ratio - 1 / batch)


def crossing_cell(curves: dict[int, Curve]) -> str:
    return ", ".join(dict.fromkeys(str(first_at_target(c) or f"not by {max(c)}") for c in curves.values()))


def table(runs: Runs) -> list[str]:
    """The rows of the README table."""
    rows, shown = [], None
    for (s, m), curves in sorted(runs.items()):
        batch = f"{int(s * TOKENS):,} ({'benchmark' if s == 1 else f'{s:g}x'})" if s != shown else ""
        shown = s
        loss = mean(c[CLAIM_STEP] for c in curves.values())
        rows.append(f"| {batch} | {m} | {loss:.4f} | {crossing_cell(curves)} | {len(curves)} |".replace("|  |", "| |"))
    return rows


def report(runs: Runs) -> None:
    print("| tokens per step | lr multiple | val loss at step 2430 | first step at or below 3.28 | runs |")
    print("|---|---|---|---|---|")
    print("\n".join(table(runs)))

    print("\n2x batch against the benchmark batch, same seed")
    for m in (1.0, 0.7):
        for seed, curve in runs[2.0, m].items():
            steps, base = first_at_target(curve), first_at_target(runs[1.0, 1.0][seed])
            print(f"lr {m}, seed {seed}: {steps} / {base} steps = {steps / base:.3f}, tokens x{2 * steps / base:.3f}")

    print("\n0.7x lr (seed 5001) against 1.0x lr: largest lead, the step it is lost, gap at the last shared eval")
    for s in BATCH.values():
        low = runs[s, 0.7][PAIRED_SEED]
        for seed, base in runs[s, 1.0].items():
            gap = lead(low, base)
            best, at = min((g, step) for step, g in gap.items() if step >= 500)
            lost, last = overtaken_at(low, base), max(gap)
            print(f"{s:g}x, 1.0x seed {seed}: {best:+.3f} at {at}, lost at {lost:.0f}, {gap[last]:+.4f} at {last}")

    base = average(runs[1.0, 1.0])
    print("\nsteps another batch needs for the benchmark batch's loss, as a ratio, and the B_crit it implies")
    for step in (250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, CLAIM_STEP):
        cells = []
        for s in (0.5, 2.0):
            at = step_at_loss(average(runs[s, 1.0]), base[step])
            cells.append(
                f"{s:g}x: {at / step:.2f} (B_crit {critical_batch(s, at / step):.1f}x)" if at else f"{s:g}x: never"
            )
        print(f"step {step:<5} loss {base[step]:.3f}   {'   '.join(cells)}")


COLOR = {0.25: "#5a8fc4", 0.5: "#3a74b5", 1.0: "#1f5599", 2.0: "#0b2f63"}  # one hue, darker with batch
INK, MUTED = "#222222", "#666666"


def axes(title: str, ylabel: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    ax.set_xlabel("step", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, color=INK, fontsize=10.5, loc="left")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)
    return fig, ax


def note(ax, text: str, at: tuple[float, float], offset: tuple[int, int], **style) -> None:
    ax.annotate(text, at, xytext=offset, textcoords="offset points", **({"color": INK, "fontsize": 8.5} | style))


def draw_loss(runs: Runs, out: Path) -> None:
    fig, ax = axes("PR #408 trainer, same schedule and lr, four batch sizes", "val loss (trainer's Tail-EMA readout)")
    for s, color in COLOR.items():
        curves = runs[s, 1.0]
        shown = {step: loss for step, loss in average(curves).items() if step >= 250}
        label = f"{s:g}× batch ({int(s * TOKENS):,} tokens), n={len(curves)}"
        ax.plot(list(shown), list(shown.values()), color=color, linewidth=2, label=label)
        end = max(shown)
        note(ax, f"{s:g}×", (end, shown[end]), (8, -13 if s == 1 else -3), fontsize=9)
        crossings = [first_at_target(c) for c in curves.values()]
        if all(crossings):
            middle = mean(crossings)
            ax.plot([middle], [TARGET], "o", markersize=8, color=color, markeredgecolor="white", markeredgewidth=2)
            place = {"offset": (-8, -14), "ha": "right"} if s > 1 else {"offset": (0, 9), "ha": "center"}
            note(ax, "steps " + ", ".join(map(str, crossings)), (middle, TARGET), **place)
    ax.axhline(TARGET, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    note(ax, "target 3.28", (260, TARGET), (0, 4), color=MUTED)
    ax.set(xlim=(250, 3000), ylim=(3.15, 4.25))
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)


def draw_lr(runs: Runs, out: Path) -> None:
    fig, ax = axes("0.7× lr against 1.0× lr at the same seed, four batch sizes", "val loss, 0.7× lr minus 1.0× lr")
    for s, color in reversed(COLOR.items()):
        low, base = runs[s, 0.7][PAIRED_SEED], runs[s, 1.0][PAIRED_SEED]
        shown = {step: gap for step, gap in lead(low, base).items() if step >= 500}
        ax.plot(list(shown), list(shown.values()), color=color, linewidth=2, label=f"{s:g}× batch")
        box = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}
        note(ax, f"{s:g}×", (1500, shown[1500]), (0, 0), ha="center", va="center", fontsize=9, bbox=box)
    ax.axhline(0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    note(ax, "above: 0.7× is behind", (510, 0), (0, 5), color=MUTED)
    note(ax, "below: 0.7× is ahead", (510, 0), (0, -12), color=MUTED)
    ax.set(xlim=(500, 3000), ylim=(-0.055, 0.02))
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)


if __name__ == "__main__":
    loaded = load(HERE / "code_logs")
    report(loaded)
    draw_loss(loaded, HERE / "batch_scan.png")
    draw_lr(loaded, HERE / "lr_lead.png")
