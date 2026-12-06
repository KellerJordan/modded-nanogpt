"""CPU checks of PAIRED_REACH_STAGES on record #92 (experiment/paired-schedule-92-h100): track_1_short/config.py (knob,
per-stage window, proof line), the window's path (TrainingManager -> ForwardScheduleConfig.ws_paired -> model/gpt.py,
and the step-graph key), train_gpt.py's proof line, and the record folder's pool kit.

No GPU, no triton, no FA3: gpt.py's window block runs from the file's own source, triton-backed imports are stubbed;
the FA3 windows themselves are checked on the node (records/.../gpu_check.py).

    python -m unittest discover -s tests -p 'test_paired_schedule_92_h100.py' -v
"""
import os
import re
import subprocess
import sys
import textwrap
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short import config  # noqa: E402
from track_1_short.config import BLOCK_SIZE, TRAINING_STAGES  # noqa: E402

for name, attr in (("track_1_short.ngram_table", "ngram_row_ids"), ("track_1_short.perf.pinned_batches",
                                                                       "PinnedBatchStaging")):
    if name not in sys.modules:  # data.py's triton-backed imports (capture_plan imports data)
        stub = types.ModuleType(name)
        setattr(stub, attr, None)
        sys.modules[name] = stub
from track_1_short.perf.cuda_graphs.capture_plan import StepGraphKey, step_graph_key  # noqa: E402
from track_1_short.schedule import TrainingSchedule  # noqa: E402

KIT = ROOT / "records/track_1_short/2026-12-06_PairedWindowScheduleOn92"
GPT = ROOT / "track_1_short/model/gpt.py"
PAIRED, LONG = (0, 2, 5), (3, 10)
STAGE_WS = [s.window_sizes[0] * BLOCK_SIZE for s in TRAINING_STAGES]
SCHEDULE = (64, 64, 64, 128, 128)


def window_block():
    """gpt.py forward's window lines, from `bm_sizes = ...` through the paired loop, as one code block."""
    lines = GPT.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("bm_sizes = ["))
    end = next(i for i, l in enumerate(lines) if l.strip() == "bm_sizes[i] = ws_paired")
    return textwrap.dedent("\n".join(lines[start:end + 1]))


def run_windows(ws_short, ws_long, ws_paired):
    env = dict(ws_short=ws_short, ws_long=ws_long, LONG_WINDOW_LAYERS=LONG, PAIRED_HEAD_LAYERS=PAIRED,
               self=types.SimpleNamespace(num_layers=11),
               schedule_cfg=types.SimpleNamespace(ws_paired=ws_paired))
    exec(window_block(), env)
    return env["bm_sizes"]


class PairedSchedule92H100(unittest.TestCase):
    def test_default_and_windows(self):
        self.assertEqual(config.PAIRED_REACH_STAGES, SCHEDULE)  # the branch's setting, no environment
        self.assertEqual(STAGE_WS, [128, 384, 640, 640, 768])  # record #92's stage windows
        self.assertEqual([config.stage_paired_window(s) for s in TRAINING_STAGES], [128, 128, 128, 256, 256])
        self.assertEqual([config.stage_paired_window(s, (0,) * 5) for s in TRAINING_STAGES], STAGE_WS)
        # stage 3 and the taper share ws_short but not the paired window: the reason for ws_paired
        self.assertEqual(STAGE_WS[2], STAGE_WS[3])
        self.assertNotEqual(config.stage_paired_window(TRAINING_STAGES[2]),
                            config.stage_paired_window(TRAINING_STAGES[3]))

    def test_proof_line(self):
        self.assertEqual(config.paired_reach_proof_line(),
                         "PAIRED_REACH_STAGES=64,64,64,128,128 paired_reach stages=64,64,64,128,128 val=128 "
                         "record=64,192,320,320,384 layers=0,2,5")
        self.assertIn("stages=64,192,320,320,384 val=384", config.paired_reach_proof_line((0,) * 5))

    def test_env_values(self):
        code = "from track_1_short import config; print(config.PAIRED_REACH_STAGES)"
        for value, ok in (("0,0,0,0,0", True), ("128,128,128,128,128", True), ("64,128", False),
                          ("64,64,64,128,100", False), ("64,64,64,128,-64", False)):
            env = dict(os.environ, PAIRED_REACH_STAGES=value)
            done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(done.returncode == 0, ok, (value, done.stderr[-300:]))
            if ok:
                self.assertEqual(done.stdout.strip(), str(tuple(int(x) for x in value.split(","))))

    def test_gpt_windows(self):
        cases = [(s, ws, s.window_sizes[1] * BLOCK_SIZE) for s, ws in zip(TRAINING_STAGES, STAGE_WS)]
        cases.append((TRAINING_STAGES[-1], STAGE_WS[-1], config.WS_POST_YARN_EXT * BLOCK_SIZE))  # final validation
        for stage, ws, ws_long in cases:
            record = [ws_long if i in LONG else ws for i in range(11)]  # gpt.py at 4ea6b93
            self.assertEqual(run_windows(ws, ws_long, config.stage_paired_window(stage, (0,) * 5)), record)
            capped = run_windows(ws, ws_long, config.stage_paired_window(stage))
            for i in range(11):
                expect = config.stage_paired_window(stage) if i in PAIRED else record[i]
                self.assertEqual(capped[i], expect, (stage.window_sizes, i))

    def test_graph_keys_follow_the_stage(self):
        self.assertIn("ws_paired", StepGraphKey._fields)
        args = config.Hyperparameters()
        import torch
        schedule = TrainingSchedule(TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations,
                                    torch.device("cpu"), config.LR_COOLDOWN_FRAC, config.SPLIT_EMBED_STAGE,
                                    config.WS_POST_YARN_EXT)
        keys = [step_graph_key(schedule, [0] * schedule.total_steps, s, 8) for s in range(schedule.total_steps)]
        for step, key in enumerate(keys):
            stage, _ = schedule.lookup(step)
            self.assertEqual(key.ws_paired, config.stage_paired_window(stage), step)
        # one key per (stage geometry, paired window): no two stages with different windows share a key
        by_key = {}
        for step, key in enumerate(keys):
            by_key.setdefault(key, set()).add(key.ws_paired)
        self.assertTrue(all(len(v) == 1 for v in by_key.values()))

    def test_wiring(self):
        gpt = GPT.read_text()
        self.assertIn("    ws_paired: int  # paired layers' window", gpt)
        self.assertIn("        ws_paired = schedule_cfg.ws_paired\n", gpt)
        self.assertEqual(gpt.count("bm_size=bm_sizes[i],"), 1)
        self.assertNotIn("paired_window_tokens", gpt)
        training = (ROOT / "track_1_short/training.py").read_text()
        self.assertEqual(training.count("self.ws_paired = stage_paired_window(stage)"), 2)  # reset + advance
        self.assertIn("            ws_paired = self.ws_paired,\n", training)
        graphs = (ROOT / "track_1_short/perf/cuda_graphs/step_graphs.py").read_text()
        self.assertIn("        ws_paired=cfg.ws_paired,\n", graphs)
        trainer = (ROOT / "train_gpt.py").read_text()
        self.assertEqual(trainer.count("print0(paired_reach_proof_line(), console=True)"), 1)

    def test_pool_statistics(self):
        sys.path.insert(0, str(KIT))
        try:
            import pool_statistics as stats
        finally:
            sys.path.remove(str(KIT))
        self.assertEqual(stats.EXPECTED_STEPS, 1194)
        line = config.paired_reach_proof_line()
        self.assertTrue(stats.REACH_ON.search(f"log start\n{line}\nstep:0"))
        self.assertFalse(stats.REACH_ON.search(config.paired_reach_proof_line((128,) * 5)))
        self.assertTrue(stats.REACH_ANY.search(config.paired_reach_proof_line((0,) * 5)))
        source = (ROOT / "track_1_short/config.py").read_text() + (ROOT / "train_gpt.py").read_text()
        self.assertFalse(stats.REACH_ANY.search(source))

    def test_kit(self):
        pool = (KIT / "run_pool.sh").read_text()
        self.assertIn("record_commit=4ea6b937337a4889b8cfe3f38a93d120048d8f71", pool)
        self.assertIn("record=$root/../modded-nanogpt-record-92", pool)
        self.assertIn('[[ -z "${PAIRED_REACH_STAGES+x}" ]]', pool)
        self.assertIn("here=$root/records/track_1_short/2026-12-06_PairedWindowScheduleOn92", pool)
        node = (KIT / "node.sh").read_text()
        self.assertIn("here=records/track_1_short/2026-12-06_PairedWindowScheduleOn92", node)
        self.assertIn('python "$here/gpu_check.py"', node)
        for path in [*KIT.glob("*.py"), *KIT.glob("*.sh")]:
            self.assertNotRegex(path.read_text(), re.compile(r"stratif|#414|5df6c16|ssmax|PAIRED_REACH=|128On92", re.I),
                                path.name)


if __name__ == "__main__":
    unittest.main()
