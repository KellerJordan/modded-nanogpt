"""CPU checks of PAIRED_REACH on record #92 (experiment/paired-window-92-h100): track_1_short/config.py (knob,
window, proof line), its use in model/gpt.py (FA3 windows of the paired layers) and train_gpt.py (proof line), and
the record folder's pool kit.

No GPU, no triton, no FA3: gpt.py's window block runs from the file's own source; the FA3 window itself is checked
on the node (records/.../gpu_check.py).

    python -m unittest discover -s tests -p 'test_paired_window_92_h100.py' -v
"""
import os
import re
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short import config  # noqa: E402
from track_1_short.config import BLOCK_SIZE, TRAINING_STAGES  # noqa: E402

KIT = ROOT / "records/track_1_short/2026-12-06_PairedWindow128On92"
GPT = ROOT / "track_1_short/model/gpt.py"
PAIRED, LONG = (0, 2, 5), (3, 10)
STAGE_WS = [s.window_sizes[0] * BLOCK_SIZE for s in TRAINING_STAGES]


def window_block():
    """gpt.py forward's window lines, from `bm_sizes = ...` through the PAIRED_REACH loop, as one code block."""
    lines = GPT.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("bm_sizes = ["))
    end = next(i for i, l in enumerate(lines) if l.strip() == "bm_sizes[i] = ws_paired")
    return textwrap.dedent("\n".join(lines[start:end + 1]))


def run_windows(ws_short, ws_long, reach):
    env = dict(ws_short=ws_short, ws_long=ws_long, LONG_WINDOW_LAYERS=LONG, PAIRED_HEAD_LAYERS=PAIRED,
               self=type("M", (), {"num_layers": 11})(),
               paired_window_tokens=lambda ws: config.paired_window_tokens(ws, reach))
    exec(window_block(), env)
    return env["bm_sizes"]


def record_windows(ws_short, ws_long):
    """Record #92's list (gpt.py at 4ea6b93)."""
    return [ws_long if i in LONG else ws_short for i in range(11)]


class PairedReach92H100(unittest.TestCase):
    def test_default_and_window(self):
        self.assertEqual(config.PAIRED_REACH, 128)  # the branch's setting, no environment
        self.assertEqual(STAGE_WS, [128, 384, 640, 640, 768])  # record #92's stage windows
        self.assertEqual([config.paired_window_tokens(w) for w in STAGE_WS], [128, 256, 256, 256, 256])
        self.assertEqual([config.paired_window_tokens(w, 0) for w in STAGE_WS], STAGE_WS)

    def test_proof_line(self):
        self.assertEqual(config.paired_reach_proof_line(),
                         "PAIRED_REACH=128 paired_reach stages=64,128,128,128,128 val=128 "
                         "record=64,192,320,320,384 layers=0,2,5")
        self.assertIn("stages=64,192,320,320,384 val=384", config.paired_reach_proof_line(0))

    def test_env_values(self):
        code = "from track_1_short import config; print(config.PAIRED_REACH)"
        for value, ok in (("0", True), ("64", True), ("256", True), ("100", False), ("-64", False)):
            env = dict(os.environ, PAIRED_REACH=value)
            done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(done.returncode == 0, ok, (value, done.stderr[-300:]))
            if ok:
                self.assertEqual(done.stdout.strip(), value)

    def test_windows_every_stage_and_validation(self):
        cases = [(ws, s.window_sizes[1] * BLOCK_SIZE) for s, ws in zip(TRAINING_STAGES, STAGE_WS)]
        cases.append((STAGE_WS[-1], config.WS_POST_YARN_EXT * BLOCK_SIZE))  # final validation
        for ws, ws_long in cases:
            record = record_windows(ws, ws_long)
            self.assertEqual(run_windows(ws, ws_long, 0), record)  # knob off = record #92
            capped = run_windows(ws, ws_long, 128)
            for i in range(11):
                self.assertEqual(capped[i], min(ws, 256) if i in PAIRED else record[i], (ws, i))

    def test_wiring(self):
        gpt = GPT.read_text()
        self.assertIn("from track_1_short.config import paired_window_tokens\n", gpt)
        self.assertEqual(gpt.count("bm_size=bm_sizes[i],"), 1)
        self.assertEqual(gpt.count("paired_window_tokens("), 1)
        trainer = (ROOT / "train_gpt.py").read_text()
        self.assertEqual(trainer.count("print0(paired_reach_proof_line(), console=True)"), 1)
        self.assertIn("    paired_reach_proof_line,\n", trainer)

    def test_pool_statistics(self):
        sys.path.insert(0, str(KIT))
        try:
            import pool_statistics as stats
        finally:
            sys.path.remove(str(KIT))
        self.assertEqual(stats.EXPECTED_STEPS, 1194)  # record #92's step count (our earlier #92 pool)
        line = config.paired_reach_proof_line()
        self.assertTrue(stats.REACH_ON.search(f"log start\n{line}\nstep:0"))
        self.assertFalse(stats.REACH_ON.search(config.paired_reach_proof_line(64)))
        self.assertTrue(stats.REACH_ANY.search(config.paired_reach_proof_line(0)))
        # The logged source (f-strings, indented code) must not count as a proof line.
        source = (ROOT / "track_1_short/config.py").read_text() + (ROOT / "train_gpt.py").read_text()
        self.assertFalse(stats.REACH_ANY.search(source))

    def test_kit(self):
        pool = (KIT / "run_pool.sh").read_text()
        self.assertIn("record_commit=4ea6b937337a4889b8cfe3f38a93d120048d8f71", pool)
        self.assertIn("record=$root/../modded-nanogpt-record-92", pool)
        self.assertIn('[[ -z "${PAIRED_REACH+x}" ]]', pool)
        self.assertIn("here=$root/records/track_1_short/2026-12-06_PairedWindow128On92", pool)
        node = (KIT / "node.sh").read_text()
        self.assertIn("here=records/track_1_short/2026-12-06_PairedWindow128On92", node)
        self.assertIn('python "$here/gpu_check.py"', node)
        for path in [*KIT.glob("*.py"), *KIT.glob("*.sh")]:  # the README cites PR #414 on purpose
            self.assertNotRegex(path.read_text(), re.compile("stratif|#414|5df6c16|ssmax", re.I), path.name)


if __name__ == "__main__":
    unittest.main()
