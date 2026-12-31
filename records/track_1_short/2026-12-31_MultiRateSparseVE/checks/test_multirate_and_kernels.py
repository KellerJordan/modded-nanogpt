"""Standalone CPU unit tests for the multi-rate sparse cadence and static input copy kernel."""
import ast
import math
import os
import pathlib
import sys
import unittest

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
os.environ["CUDA_VISIBLE_DEVICES"] = ""


class TestMultiRateSparseVE(unittest.TestCase):
    def test_modified_files_parse(self):
        files = [
            "train_gpt.py",
            "track_1_short/ngram_table.py",
            "track_1_short/training.py",
            "track_1_short/tail_average.py",
            "track_1_short/model/gpt.py",
            "track_1_short/perf/kernels/value_embed.py",
            "track_1_short/perf/kernels/copy_inputs.py",
            "track_1_short/perf/kernels/ngram_adam.py",
            "track_1_short/perf/cuda_graphs/step_graphs.py",
        ]
        for rel in files:
            ast.parse((REPO / rel).read_text(), filename=rel)

    def test_multirate_cadence_and_sde_invariants(self):
        import track_1_short.ngram_table as nt
        import track_1_short.tail_average as ta
        import track_1_short.perf.pinned_batches as pb
        import track_1_short.perf.row_prefetch as rp

        # Load value_embed_betas_and_wd_mul from training.py without importing GPU-only kernels.
        tr_tree = ast.parse((REPO / "track_1_short/training.py").read_text(), filename="training.py")
        tr_ns = {
            "NGRAM_ADAM_PERIOD4_START": nt.NGRAM_ADAM_PERIOD4_START,
            "NGRAM_ADAM_PERIOD8_START": nt.NGRAM_ADAM_PERIOD8_START,
        }
        keep_nodes = [
            node for node in tr_tree.body
            if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id.startswith("VALUE_EMBED_") for t in node.targets))
            or (isinstance(node, ast.FunctionDef) and node.name == "value_embed_betas_and_wd_mul")
        ]
        exec(compile(ast.Module(body=keep_nodes, type_ignores=[]), "training.py", "exec"), tr_ns)
        value_embed_betas_and_wd_mul = tr_ns["value_embed_betas_and_wd_mul"]
        ve_base_betas = tr_ns["VALUE_EMBED_BETAS"]

        total_steps = 1495
        scheduled_iters = 1475
        updates = [s for s in range(total_steps) if nt.is_update_step(s)]
        self.assertEqual(len(updates), 313)
        self.assertEqual(updates[-1], 1491)

        cycle_ends = [*updates, total_steps - 1]
        cycle_lengths = np.diff([-1, *cycle_ends])
        self.assertEqual(int(cycle_lengths.max()), 8)
        self.assertLessEqual(int(cycle_lengths.max()), nt.MAX_CYCLE_STEPS)
        self.assertLess(rp.PREP_SLACK_STEPS + nt.MAX_CYCLE_STEPS, pb.PINNED_BATCH_SLOTS)

        for idx, s in enumerate(updates, start=1):
            rate, decay, beta2, hit_bias, hit_damp = nt.ngram_step_schedule(s, scheduled_iters, total_steps)
            if s >= nt.NGRAM_ADAM_PERIOD8_START:
                cadence = 8
                self.assertAlmostEqual(beta2, nt.NGRAM_ADAM_BETA2 ** 4, places=12)
                exp_event = (
                    nt.NGRAM_ADAM_PERIOD4_START // 2
                    + (nt.NGRAM_ADAM_PERIOD8_START - nt.NGRAM_ADAM_PERIOD4_START) // 4
                    + (s + 1 - nt.NGRAM_ADAM_PERIOD8_START) // 8
                )
            elif s >= nt.NGRAM_ADAM_PERIOD4_START:
                cadence = 4
                self.assertAlmostEqual(beta2, nt.NGRAM_ADAM_BETA2 ** 2, places=12)
                exp_event = nt.NGRAM_ADAM_PERIOD4_START // 2 + (s + 1 - nt.NGRAM_ADAM_PERIOD4_START) // 4
            else:
                cadence = 2
                self.assertAlmostEqual(beta2, nt.NGRAM_ADAM_BETA2, places=12)
                exp_event = (s + 1) // 2
            self.assertEqual(exp_event, idx, f"event index mismatch at step {s}")
            wd_per_step = ((rate / nt.NGRAM_LR_MUL) ** 2 * decay) / cadence
            self.assertAlmostEqual(wd_per_step, 2.5, places=11)
            self.assertTrue(math.isfinite(hit_bias) and math.isfinite(hit_damp))

            ve_betas, ve_wd, ve_lr_scale = value_embed_betas_and_wd_mul(s)
            ve_wd_per_step = ((ve_lr_scale ** 2) * ve_wd) / cadence
            self.assertAlmostEqual(ve_wd_per_step, 2.5, places=11)
            self.assertAlmostEqual(ve_betas[1], ve_base_betas[1] ** (cadence // 2), places=12)

        self.assertAlmostEqual(ta.VALUE_EMBED_AVG_RATE_PERIOD8, 1.0 - (1.0 - ta.TAIL_AVG_RATE) ** 2, places=12)

    def test_copy_static_inputs_and_copier_cpu_exact(self):
        import torch
        from track_1_short.perf.kernels.copy_inputs import StaticInputCopier, copy_static_inputs

        rng = torch.Generator().manual_seed(461)
        srcs = (
            torch.randint(0, 50257, (4096,), dtype=torch.int32, generator=rng),
            torch.randint(0, 50257, (4096,), dtype=torch.int64, generator=rng),
            torch.tensor([0, 1024, 2048, 4096], dtype=torch.int32),
            torch.randint(0, 100000, (8192,), dtype=torch.int32, generator=rng),
            torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32),
            torch.tensor([0.25], dtype=torch.float32),
        )
        dsts = tuple(torch.zeros_like(t) for t in srcs)
        copy_static_inputs(srcs, dsts)
        for s, d in zip(srcs, dsts):
            self.assertTrue(torch.equal(s, d))

        dsts2 = tuple(torch.zeros_like(t) for t in srcs)
        StaticInputCopier(dsts2).copy(srcs)
        for s, d in zip(srcs, dsts2):
            self.assertTrue(torch.equal(s, d))


if __name__ == "__main__":
    unittest.main()
