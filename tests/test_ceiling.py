"""Decode-ceiling arithmetic: concurrency, draft weights, looped MoE, and input checks.

Run from the repo root:

  python3 -m unittest discover -s tests -p 'test_ceiling.py' -v
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "skills", "inference-optimisation", "scripts", "ceiling.py")
EXAMPLE = os.path.join(ROOT, "skills", "inference-optimisation", "examples", "ceiling-ornith-b390.json")


def _load_ceiling():
    spec = importlib.util.spec_from_file_location("ceiling_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ceiling = _load_ceiling()


def _cell(text, concurrency, drafts, accept, context_index=0):
    """Integer tok/s from one printed decode row. context_index 0 is the first context."""
    header = "Decode ceiling, concurrency %s (aggregate tok/s):" % concurrency
    lines = text.splitlines()
    try:
        start = lines.index(header)
    except ValueError:
        raise AssertionError("missing %r in:\n%s" % (header, text))
    for line in lines[start + 1:]:
        if not line.strip() or line.startswith("Prefill") or line.startswith("KV") or line.startswith("Decode ceiling"):
            break
        parts = line.split()
        if not parts or parts[0] == "drafts":
            continue
        if parts[0] == str(drafts) and float(parts[1]) == float(accept):
            return int(parts[2 + context_index])
    raise AssertionError("missing drafts=%s accept=%s under concurrency %s" % (drafts, accept, concurrency))


def _dense(extra=None):
    model = {
        "bandwidth_gbs": 100,
        "dense_gb": 10,
        "lm_head_gb": 0,
        "experts_gb": 0,
    }
    if extra:
        model.update(extra)
    return model


class DecodeCeilingTest(unittest.TestCase):
    def test_stock_ornith_b390_matches_corrected_ceilings(self):
        """examples/ceiling-ornith-b390.json at 4K: c1 68, c4 no-draft 142, c4 2-draft 174.

        c1 is unchanged from the shipped script. c4 used to print 567 and 648 because
        concurrency was counted twice and draft weights were charged per stream.
        """
        with open(EXAMPLE, encoding="utf-8") as handle:
            model = json.load(handle)
        ctx = 4096
        self.assertEqual(round(ceiling.decode_ceiling(model, 0, 1.0, ctx, 1)), 68)
        self.assertEqual(round(ceiling.decode_ceiling(model, 0, 1.0, ctx, 4)), 142)
        self.assertEqual(round(ceiling.decode_ceiling(model, 2, 2.5, ctx, 4)), 174)
        # n=1 speculative rows stay put: draft*n and the trailing *n were both no-ops there.
        self.assertEqual(round(ceiling.decode_ceiling(model, 1, 1.74, ctx, 1)), 88)
        self.assertEqual(round(ceiling.decode_ceiling(model, 2, 2.5, ctx, 1)), 102)
        self.assertNotIn("layer_visit_multiplier", model)

    def test_cli_stock_example_prints_corrected_table(self):
        proc = subprocess.run(
            [sys.executable, SCRIPT, EXAMPLE],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("bandwidth 115 GB/s, peak 36 TFLOPS, MFU 0.5", proc.stdout)
        self.assertNotIn("layer visit multiplier", proc.stdout)
        self.assertEqual(_cell(proc.stdout, 1, 0, 1.0), 68)
        self.assertEqual(_cell(proc.stdout, 4, 0, 1.0), 142)
        self.assertEqual(_cell(proc.stdout, 4, 2, 2.5), 174)
        # The double-counted c4 figures from the unfixed script.
        self.assertNotIn("567", proc.stdout)
        self.assertNotIn("648", proc.stdout)

    def test_pr13_batched_draft_cancellation_case(self):
        """100 GB/s, n=4, accept=2, 1.0 GB verify, 0.25 GB draft -> 640 tok/s.

        Fixing only the trailing *n yields 400. Fixing only the draft*n multiplier
        yields 2560. The shipped script prints 1600. 640 is the value with both fixed.
        """
        model = {
            "bandwidth_gbs": 100,
            "dense_gb": 1.0,
            "lm_head_gb": 0,
            "experts_gb": 0,
            "draft_layer_gb": 0.25,
            "draft_head_gb": 0,
        }
        self.assertEqual(ceiling.step_bytes_gb(model, drafts=1, ctx=0, n=4), 1.25)
        self.assertEqual(ceiling.decode_ceiling(model, 1, 2, 0, 4), 640)

    def test_dense_model_scales_linearly_with_concurrency(self):
        """Issue #1: 10 GB of weights at 100 GB/s. Physical max is 10 tok/s per stream."""
        model = _dense()
        self.assertEqual(ceiling.decode_ceiling(model, 0, 1, 0, 1), 10)
        self.assertEqual(ceiling.decode_ceiling(model, 0, 1, 0, 2), 20)
        self.assertEqual(ceiling.decode_ceiling(model, 0, 1, 0, 4), 40)

    def test_kv_and_recurrent_state_stay_per_stream(self):
        """Shared weights grow the aggregate with n. Per-stream bytes do not."""
        kv = _dense({"dense_gb": 0, "kv_bytes_per_token": 1e9})
        self.assertEqual(ceiling.decode_ceiling(kv, 0, 1, 1, 1), 100)
        self.assertEqual(ceiling.decode_ceiling(kv, 0, 1, 1, 4), 100)
        # One extra KV read per verify row, still multiplied by the stream count.
        per_row = _dense({"dense_gb": 0, "kv_bytes_per_token": 1e9, "kv_per_verify_row": True})
        self.assertEqual(ceiling.step_bytes_gb(per_row, drafts=1, ctx=1, n=2), 4)

        state = _dense({"dense_gb": 0, "recurrent_state_gb": 1})
        # 2 GB per stream (read + write). Aggregate stays flat when state dominates.
        self.assertEqual(ceiling.decode_ceiling(state, 0, 1, 0, 1), 50)
        self.assertEqual(ceiling.decode_ceiling(state, 0, 1, 0, 4), 50)

        shared = _dense()
        self.assertEqual(ceiling.step_bytes_gb(shared, 0, 0, 1), ceiling.step_bytes_gb(shared, 0, 0, 4))

    def test_layer_visit_multiplier_scales_dense_and_experts_only(self):
        """A looped MoE such as inkling2_loop re-reads dense and expert bytes, not KV or the LM head."""
        plain = _dense()
        doubled = _dense({"layer_visit_multiplier": 2})
        explicit = _dense({"layer_visit_multiplier": 1})
        self.assertEqual(ceiling.decode_ceiling(plain, 0, 1, 0, 1), 10)
        self.assertEqual(ceiling.decode_ceiling(doubled, 0, 1, 0, 1), 5)
        self.assertEqual(ceiling.decode_ceiling(explicit, 0, 1, 0, 1), 10)
        self.assertEqual(ceiling.layer_visit_multiplier(plain), 1.0)

        # 8 GB dense + 8 GB active experts, 2 GB LM head, 1 GB KV. Visits scale only the first two.
        looped = {
            "bandwidth_gbs": 100,
            "dense_gb": 8,
            "experts_gb": 256,
            "top_k": 8,
            "n_experts": 256,
            "lm_head_gb": 2,
            "kv_bytes_per_token": 1e9,
            "layer_visit_multiplier": 2,
        }
        once = dict(looped)
        once["layer_visit_multiplier"] = 1
        self.assertAlmostEqual(ceiling.step_bytes_gb(once, 0, 1, 1), 19)
        self.assertAlmostEqual(ceiling.step_bytes_gb(looped, 0, 1, 1), 35)
        self.assertAlmostEqual(ceiling.decode_ceiling(looped, 0, 1, 1, 1), 100 / 35)

        # Draft weights are a separate read and are not multiplied by layer visits or by n.
        draft = _dense({
            "dense_gb": 0,
            "draft_layer_gb": 1,
            "draft_head_gb": 0,
            "layer_visit_multiplier": 2,
        })
        self.assertEqual(ceiling.step_bytes_gb(draft, drafts=1, ctx=0, n=4), 1)
        self.assertEqual(ceiling.decode_ceiling(draft, 1, 1, 0, 4), 400)

    def test_validation_rejects_non_positive_bandwidth_concurrency_and_accept(self):
        cases = [
            ("bandwidth", {"bandwidth_gbs": 0, "dense_gb": 1, "lm_head_gb": 0}, 0, 1, 1),
            ("bandwidth", {"bandwidth_gbs": -5, "dense_gb": 1, "lm_head_gb": 0}, 0, 1, 1),
            ("concurrency", _dense(), 0, 1, 0),
            ("concurrency", _dense(), 0, 1, -2),
            ("accept", _dense(), 0, 0, 1),
            ("accept", _dense(), 0, -0.5, 1),
        ]
        for name, model, drafts, accept, n in cases:
            with self.subTest(field=name, accept=accept, n=n, bandwidth=model["bandwidth_gbs"]):
                with self.assertRaisesRegex(ValueError, "%s must be positive" % name):
                    ceiling.decode_ceiling(model, drafts, accept, 0, n)

        with self.assertRaisesRegex(ValueError, "concurrency must be positive"):
            ceiling.validate(_dense({"concurrency": [1, 0]}))
        with self.assertRaisesRegex(ValueError, "accept must be positive"):
            ceiling.validate(_dense({"spec": [{"drafts": 1, "accept": -1}]}))
        with self.assertRaisesRegex(ValueError, "bandwidth must be positive"):
            ceiling.validate({"bandwidth_gbs": 0, "dense_gb": 1, "lm_head_gb": 0})
        with self.assertRaisesRegex(ValueError, "layer_visit_multiplier must be positive"):
            ceiling.validate(_dense({"layer_visit_multiplier": 0}))
        with self.assertRaisesRegex(ValueError, "layer_visit_multiplier must be positive"):
            ceiling.decode_ceiling(_dense({"layer_visit_multiplier": -2}), 0, 1, 0, 1)

    def test_cli_rejects_non_positive_inputs_without_a_table(self):
        bad = {
            "bandwidth_gbs": -1,
            "peak_tflops": 1,
            "mfu": 0.5,
            "dense_gb": 1,
            "lm_head_gb": 0,
            "active_params_b": 1,
            "spec": [{"drafts": 0, "accept": 1.0}],
            "contexts": [4096],
            "concurrency": [1],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(bad, handle)
            proc = subprocess.run(
                [sys.executable, SCRIPT, path],
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ceiling.py: bandwidth must be positive", proc.stderr)
        self.assertNotIn("Decode ceiling", proc.stdout)

        bad["bandwidth_gbs"] = 100
        bad["concurrency"] = [0]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(bad, handle)
            proc = subprocess.run(
                [sys.executable, SCRIPT, path],
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("concurrency must be positive", proc.stderr)

        bad["concurrency"] = [1]
        bad["spec"] = [{"drafts": 2, "accept": 0}]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(bad, handle)
            proc = subprocess.run(
                [sys.executable, SCRIPT, path],
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("accept must be positive", proc.stderr)


if __name__ == "__main__":
    unittest.main()
