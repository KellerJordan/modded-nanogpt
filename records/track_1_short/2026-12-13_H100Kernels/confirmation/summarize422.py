"""Recompute the confirmation statistics from the full rank-zero training logs."""
import re
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import ttest_1samp, ttest_rel


def load(folder, count):
    rows = {}
    for path in sorted((Path(__file__).parent / folder).glob('*.txt')):
        text = path.read_text()
        seed, = re.findall(r'^\[config\] steps .* = 1049; seed (\d+);', text, re.M)
        (loss, ms), = re.findall(r'^step:1049/1049 val_loss:([\d.]+) train_time:(\d+)ms ', text, re.M)
        assert int(seed) not in rows, path
        rows[int(seed)] = float(loss), int(ms) / 1000
    assert set(rows) == set(range(count)), folder
    losses, times = zip(*(rows[i] for i in range(count)))
    p = ttest_1samp(losses, 3.28, alternative='less').pvalue
    print(f'{folder} n={count}: {mean(times):.5f} +/- {stdev(times):.5f} s, '
          f'CE {mean(losses):.7f} +/- {stdev(losses):.7f}, p={p:.6g}')
    return times


if __name__ == '__main__':
    base = load('baseline_416', 6)
    test = load('this_pr', 16)
    paired = test[:len(base)]
    print('All runs: %.3f%% less time' % (100 * (1 - mean(test) / mean(base))))
    print('Paired seconds saved by seed:', [round(b - t, 3) for b, t in zip(base, paired)])
    print('Paired: %.5f s saved, %.3f%% less time, p=%.6g' % (
        mean(base) - mean(paired), 100 * (1 - mean(paired) / mean(base)),
        ttest_rel(paired, base, alternative='less').pvalue))
