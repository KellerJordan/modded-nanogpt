"""Make a standalone copy of the evidence, including the shared files of the controls."""
import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONTROLS = {'candidate-R', 'candidate-S', 'candidate-V', 'candidate-A',
            'layer-study', 'time-control'}


def validated(value):
    p = Path(value)
    if not value or p.is_absolute() or '..' in p.parts or p.as_posix() != value:
        raise ValueError('Invalid relative path in shared.csv')
    if p.parts[0] not in CONTROLS | {'candidate-X'}:
        raise ValueError('Unexpected control path')
    return p


def expand(output):
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(ROOT):
        raise ValueError('Choose a new directory outside the evidence directory')
    if any(p.is_symlink() for p in ROOT.rglob('*')):
        raise ValueError('This archive contains no symlinks')
    rows = []
    with (ROOT / 'shared.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            src = validated(row['copy_from'])
            dst = validated(row['restore_as'])
            if dst.parts[0] not in CONTROLS or not (ROOT / src).is_file() or (ROOT / dst).exists():
                raise ValueError('Bad entry in shared.csv')
            rows.append((src, dst))
    if len({dst for _, dst in rows}) != len(rows):
        raise ValueError('Duplicate destination')
    output.mkdir(mode=0o700)
    for src in sorted(ROOT.rglob('*')):
        if not src.is_file() or src in (ROOT / 'shared.csv', ROOT / 'verify.py') or '__pycache__' in src.parts:
            continue
        dst = output / src.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src == ROOT / 'README.md':
            # The expanded copy already contains every input. Show only its own check.
            instructions = src.read_text()
            if '## Run a fresh pair' in instructions:
                top, rest = instructions.split('## Run a fresh pair', 1)
                top = top.split('The primary experiment in [candidate-X]', 1)[0]
                top = top.replace('python3 -IB verify.py', 'python3 -IB recheck29.py')
                instructions = top + '## Run a fresh pair' + rest
            with dst.open('x') as out:
                out.write(instructions)
            continue
        if src.name == 'README.md' and src.parent.parent == ROOT and src.parent.name in CONTROLS:
            lines = src.read_text().splitlines(keepends=True)
            with dst.open('x') as out:
                out.writelines(s for s in lines if not s.startswith('For a standalone copy of this control,'))
            continue
        with src.open('rb') as i, dst.open('xb') as o:
            shutil.copyfileobj(i, o)
    for src, dst in rows:
        p = output / dst
        p.parent.mkdir(parents=True, exist_ok=True)
        with (output / src).open('rb') as i, p.open('xb') as o:
            shutil.copyfileobj(i, o)
    print('Restored', len(rows), 'shared control files', flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable Python assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expand', type=Path, help='Create a new, independent directory for additional checks')
    opts = parser.parse_args()
    if opts.expand is not None:
        expand(opts.expand)
    else:
        with tempfile.TemporaryDirectory() as name:
            work = Path(name) / 'expanded'
            expand(work)
            subprocess.run([sys.executable, '-IB', 'recheck29.py'], cwd=work, check=True)
