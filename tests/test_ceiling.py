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

ORNITH_STDOUT = """\
bandwidth 115 GB/s, peak 36 TFLOPS, MFU 0.5

Decode ceiling, concurrency 1 (aggregate tok/s):
  drafts accept       4K      32K     128K     256K
       0    1.0       68       58       38       27
       1   1.74       88       78       56       41
       2    2.5      102       92       70       53

Decode ceiling, concurrency 4 (aggregate tok/s):
  drafts accept       4K      32K     128K     256K
       0    1.0      142      104       54       33
       1   1.74      159      129       78       51
       2    2.5      174      148       97       67

Prefill ceiling (tok/s, practical):
     4K     3465
    32K     2386
   128K     1154
   256K      684

KV: 2.68 GB per 256K-token stream
"""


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


def _run(model):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "model.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(model, handle)
        return subprocess.run(
            [sys.executable, SCRIPT, path],
            check=False,
            capture_output=True,
            text=True,
        )


def _ornith():
    with open(EXAMPLE, encoding="utf-8") as handle:
        return json.load(handle)


class DecodeCeilingTest(unittest.TestCase):
    def test_stock_ornith_b390_matches_corrected_ceilings(self):
        """examples/ceiling-ornith-b390.json at 4K: c1 68/88/102, c4 142/159/174.

        c1 is unchanged from the shipped script. c4 used to print 567/607/648 because
        concurrency was counted twice and draft weights were charged per stream.
        """
        model = _ornith()
        ctx = 4096
        self.assertEqual(round(ceiling.decode_ceiling(model, 0, 1.0, ctx, 1)), 68)
        self.assertEqual(round(ceiling.decode_ceiling(model, 1, 1.74, ctx, 1)), 88)
        self.assertEqual(round(ceiling.decode_ceiling(model, 2, 2.5, ctx, 1)), 102)
        self.assertEqual(round(ceiling.decode_ceiling(model, 0, 1.0, ctx, 4)), 142)
        self.assertEqual(round(ceiling.decode_ceiling(model, 1, 1.74, ctx, 4)), 159)
        self.assertEqual(round(ceiling.decode_ceiling(model, 2, 2.5, ctx, 4)), 174)
        self.assertNotIn("layer_visit_multiplier", model)
        ceiling.validate(model)

    def test_cli_stock_example_prints_corrected_table(self):
        proc = subprocess.run(
            [sys.executable, SCRIPT, EXAMPLE],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, ORNITH_STDOUT)
        self.assertEqual(_cell(proc.stdout, 1, 0, 1.0), 68)
        self.assertEqual(_cell(proc.stdout, 1, 1, 1.74), 88)
        self.assertEqual(_cell(proc.stdout, 1, 2, 2.5), 102)
        self.assertEqual(_cell(proc.stdout, 4, 0, 1.0), 142)
        self.assertEqual(_cell(proc.stdout, 4, 1, 1.74), 159)
        self.assertEqual(_cell(proc.stdout, 4, 2, 2.5), 174)
        self.assertNotIn("567", proc.stdout)
        self.assertNotIn("648", proc.stdout)
        self.assertNotIn("layer visit multiplier", proc.stdout)
        self.assertNotIn("routing shared", proc.stdout)
        self.assertNotIn("max_decode_rows", proc.stdout)

    def test_pr13_batched_draft_cancellation_case(self):
        """100 GB/s, n=4, accept=2, 1.0 GB verify, 0.25 GB draft -> 640 tok/s.

        Fixing only the trailing *n yields 400. Fixing only the draft*n multiplier
        yields 2560. The shipped script prints 1600. 640 is both fixes together.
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
        """10 GB of weights at 100 GB/s. Physical max is 10 tok/s per stream."""
        model = _dense()
        self.assertEqual(ceiling.decode_ceiling(model, 0, 1, 0, 1), 10)
        self.assertEqual(ceiling.decode_ceiling(model, 0, 1, 0, 2), 20)
        self.assertEqual(ceiling.decode_ceiling(model, 0, 1, 0, 4), 40)

    def test_kv_and_recurrent_state_stay_per_stream(self):
        """Shared weights grow the aggregate with n. Per-stream bytes do not."""
        kv = _dense({"dense_gb": 0, "kv_bytes_per_token": 1e9})
        self.assertEqual(ceiling.decode_ceiling(kv, 0, 1, 1, 1), 100)
        self.assertEqual(ceiling.decode_ceiling(kv, 0, 1, 1, 4), 100)
        per_row = _dense({"dense_gb": 0, "kv_bytes_per_token": 1e9, "kv_per_verify_row": True})
        self.assertEqual(ceiling.step_bytes_gb(per_row, drafts=1, ctx=1, n=2), 4)

        state = _dense({"dense_gb": 0, "recurrent_state_gb": 1})
        self.assertEqual(ceiling.decode_ceiling(state, 0, 1, 0, 1), 50)
        self.assertEqual(ceiling.decode_ceiling(state, 0, 1, 0, 4), 50)

        shared = _dense()
        self.assertEqual(ceiling.step_bytes_gb(shared, 0, 0, 1), ceiling.step_bytes_gb(shared, 0, 0, 4))

    def test_layer_visit_multiplier_scales_dense_and_experts_not_kv_or_draft(self):
        """Checkpoint dense and expert bytes scale. KV, the LM head, and draft weights do not."""
        plain = _dense()
        doubled = _dense({"layer_visit_multiplier": 2})
        explicit = _dense({"layer_visit_multiplier": 1})
        self.assertEqual(ceiling.decode_ceiling(plain, 0, 1, 0, 1), 10)
        self.assertEqual(ceiling.decode_ceiling(doubled, 0, 1, 0, 1), 5)
        self.assertEqual(ceiling.decode_ceiling(explicit, 0, 1, 0, 1), 10)
        self.assertEqual(ceiling.layer_visit_multiplier(plain), 1.0)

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

        draft = _dense({
            "dense_gb": 0,
            "draft_layer_gb": 1,
            "draft_head_gb": 0,
            "layer_visit_multiplier": 2,
        })
        self.assertEqual(ceiling.step_bytes_gb(draft, drafts=1, ctx=0, n=4), 1)
        self.assertEqual(ceiling.decode_ceiling(draft, 1, 1, 0, 4), 400)

    def test_accept_must_lie_between_1_and_drafts_plus_one(self):
        model = _ornith()
        ceiling.decode_ceiling(model, 1, 1.74, 4096, 1)
        ceiling.decode_ceiling(model, 2, 2.5, 4096, 4)
        cases = (
            (_dense(), 0, 2, 1),
            (_dense(), 2, 50, 1),
            (_dense(), 0, 0, 1),
            (_dense(), 0, -0.5, 1),
        )
        for spec, drafts, accept, n in cases:
            with self.subTest(drafts=drafts, accept=accept):
                with self.assertRaisesRegex(ValueError, "accept must be between 1 and drafts\\+1"):
                    ceiling.decode_ceiling(spec, drafts, accept, 0, n)
        with self.assertRaisesRegex(ValueError, "accept must be between 1 and drafts\\+1"):
            ceiling.validate(_dense({"spec": [{"drafts": 0, "accept": 2}]}))
        with self.assertRaisesRegex(ValueError, "drafts must be an integer >= 0"):
            ceiling.decode_ceiling(_dense(), 0.5, 1, 0, 1)
        with self.assertRaisesRegex(ValueError, "drafts must be an integer >= 0"):
            ceiling.validate(_dense({"spec": [{"drafts": -1, "accept": 1}]}))

    def test_prefill_ceiling_scales_with_layer_visit_multiplier(self):
        linear = {
            "bandwidth_gbs": 100,
            "dense_gb": 1,
            "lm_head_gb": 0,
            "peak_tflops": 1,
            "mfu": 0.5,
            "active_params_b": 2,
            "attn_layers": 0,
        }
        self.assertEqual(ceiling.prefill_ceiling(linear, 4096), 125)
        self.assertEqual(ceiling.prefill_ceiling(dict(linear, layer_visit_multiplier=2), 4096), 62.5)

        attention = dict(linear, active_params_b=0, attn_layers=2, attn_heads=2, head_dim=2)
        once = ceiling.prefill_ceiling(attention, 4096)
        twice = ceiling.prefill_ceiling(dict(attention, layer_visit_multiplier=2), 4096)
        self.assertAlmostEqual(twice, once / 2)

        model = _ornith()
        printed = {4096: 3465, 32768: 2386, 131072: 1154, 262144: 684}
        for length, expected in printed.items():
            raw = ceiling.prefill_ceiling(model, length)
            self.assertEqual(round(raw), expected)
            self.assertAlmostEqual(ceiling.prefill_ceiling(dict(model, layer_visit_multiplier=2), length), raw / 2)

    def test_validate_rejects_non_physical_sizes(self):
        with self.assertRaisesRegex(ValueError, "dense_gb must be a non-negative finite number"):
            ceiling.validate(_dense({"dense_gb": -3, "lm_head_gb": 10}))
        with self.assertRaisesRegex(ValueError, "kv_bytes_per_token must be a non-negative finite number"):
            ceiling.validate(_dense({"kv_bytes_per_token": -1e9}))
        with self.assertRaisesRegex(ValueError, "top_k must be <= n_experts"):
            ceiling.validate(_dense({
                "dense_gb": 1,
                "experts_gb": 16,
                "top_k": 12,
                "n_experts": 8,
            }))
        with self.assertRaisesRegex(ValueError, "n_experts must be positive"):
            ceiling.validate(_dense({
                "dense_gb": 1,
                "experts_gb": 16,
                "top_k": 1,
                "n_experts": 0,
            }))
        with self.assertRaisesRegex(ValueError, "layer_visit_multiplier must be positive, got None"):
            ceiling.validate(_dense({"layer_visit_multiplier": None}))
        with self.assertRaisesRegex(ValueError, "mfu must be in \\(0, 1]"):
            ceiling.validate(_dense({"mfu": 2, "peak_tflops": 1, "active_params_b": 1}))
        with self.assertRaisesRegex(ValueError, "concurrency must be an integer >= 1"):
            ceiling.validate(_dense({"concurrency": [1.5]}))
        with self.assertRaisesRegex(ValueError, "contexts must be a list of non-negative integers"):
            ceiling.validate(_dense({"contexts": None}))
        with self.assertRaisesRegex(ValueError, "dense_gb is required"):
            ceiling.validate({"bandwidth_gbs": 100, "lm_head_gb": 0})
        with self.assertRaisesRegex(ValueError, "bandwidth must be positive"):
            ceiling.decode_ceiling({"bandwidth_gbs": 0, "dense_gb": 1, "lm_head_gb": 0}, 0, 1, 0, 1)
        with self.assertRaisesRegex(ValueError, "concurrency must be an integer >= 1"):
            ceiling.decode_ceiling(_dense(), 0, 1, 0, 0)
        with self.assertRaisesRegex(ValueError, "layer_visit_multiplier must be positive"):
            ceiling.decode_ceiling(_dense({"layer_visit_multiplier": -2}), 0, 1, 0, 1)

    def test_cli_does_not_print_a_partial_table(self):
        cases = {
            "second spec drafts": _dense({
                "peak_tflops": 1,
                "mfu": 0.5,
                "active_params_b": 1,
                "spec": [{"drafts": 0, "accept": 1}, {"drafts": -1, "accept": 1}],
                "contexts": [4096],
                "concurrency": [1],
            }),
            "accept above drafts+1": _dense({
                "spec": [{"accept": 1.5}],
                "contexts": [4096],
                "concurrency": [1],
            }),
            "negative dense": _dense({"dense_gb": -3, "lm_head_gb": 10}),
            "missing dense": {"bandwidth_gbs": 100, "lm_head_gb": 0, "concurrency": [1]},
            "null multiplier": _dense({"layer_visit_multiplier": None}),
            "top_k above n_experts": _dense({
                "experts_gb": 16,
                "top_k": 12,
                "n_experts": 8,
            }),
            "n_experts zero": _dense({
                "experts_gb": 16,
                "top_k": 1,
                "n_experts": 0,
            }),
        }
        for name, model in cases.items():
            with self.subTest(name=name):
                proc = _run(model)
                self.assertNotEqual(proc.returncode, 0, proc.stdout)
                self.assertEqual(proc.stdout, "")
                self.assertIn("ceiling.py:", proc.stderr)
                self.assertNotIn("Decode ceiling", proc.stdout)

    def test_missing_active_params_skips_prefill(self):
        proc = _run(_dense({
            "peak_tflops": 36,
            "mfu": 0.5,
            "spec": [{"drafts": 0, "accept": 1}],
            "contexts": [4096],
            "concurrency": [1],
        }))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Decode ceiling", proc.stdout)
        self.assertNotIn("Prefill", proc.stdout)
        self.assertEqual(_cell(proc.stdout, 1, 0, 1), 10)

    def test_shared_routing_and_max_decode_rows(self):
        model = _ornith()
        shared = dict(model, routing="shared")
        explicit = dict(model, routing="independent")
        self.assertEqual(round(ceiling.decode_ceiling(explicit, 0, 1.0, 4096, 4)), 142)
        self.assertEqual(round(ceiling.decode_ceiling(shared, 0, 1.0, 4096, 1)), 68)
        self.assertEqual(round(ceiling.decode_ceiling(shared, 0, 1.0, 4096, 4)), 253)
        self.assertEqual(round(ceiling.decode_ceiling(shared, 2, 2.5, 4096, 4)), 582)
        self.assertGreater(
            ceiling.decode_ceiling(shared, 2, 2.5, 4096, 4),
            ceiling.decode_ceiling(model, 2, 2.5, 4096, 4),
        )

        capped = _dense({
            "draft_layer_gb": 1,
            "draft_head_gb": 0,
            "max_decode_rows": 4,
            "spec": [{"drafts": 0, "accept": 1}, {"drafts": 2, "accept": 3}],
            "contexts": [0],
            "concurrency": [1, 4],
            "peak_tflops": 1,
            "mfu": 0.5,
            "active_params_b": 1,
        })
        self.assertEqual(ceiling.decode_ceiling(capped, 2, 3, 0, 1), 25)
        self.assertEqual(ceiling.decode_ceiling(capped, 2, 3, 0, 2), 50)
        self.assertEqual(ceiling.decode_ceiling(capped, 2, 3, 0, 4), 40)
        self.assertEqual(ceiling.decode_ceiling(capped, 0, 1, 0, 4), 40)
        proc = _run(capped)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("routing shared", _run(dict(model, routing="shared", contexts=[4096], concurrency=[4])).stdout)
        self.assertIn("drafting clamped to drafts=0 accept=1", proc.stdout)
        self.assertIn("max_decode_rows 4", proc.stdout)
        self.assertEqual(_cell(proc.stdout, 4, 2, 3), _cell(proc.stdout, 4, 0, 1))
        self.assertNotEqual(_cell(proc.stdout, 1, 2, 3), _cell(proc.stdout, 1, 0, 1))

    def test_recurrent_state_scales_with_verified_tokens(self):
        state = _dense({"dense_gb": 0, "recurrent_state_gb": 1})
        self.assertEqual(ceiling.decode_ceiling(state, 3, 4, 0, 1), 50)
        once = dict(state, recurrent_once_per_step=True)
        self.assertEqual(ceiling.decode_ceiling(once, 3, 4, 0, 1), 200)
        # A weight-loop factor is not a state-loop factor.
        self.assertEqual(ceiling.decode_ceiling(dict(state, layer_visit_multiplier=3), 3, 4, 0, 1), 50)
        self.assertEqual(ceiling.decode_ceiling(dict(state, state_visit_multiplier=2), 3, 4, 0, 1), 25)

        kv = _dense({"dense_gb": 0, "kv_bytes_per_token": 1e9, "layer_visit_multiplier": 3})
        self.assertEqual(ceiling.decode_ceiling(kv, 0, 1, 1, 1), 100)
        self.assertAlmostEqual(ceiling.decode_ceiling(dict(kv, kv_per_visit=True), 0, 1, 1, 1), 100 / 3)

    def test_sub_unit_ceilings_print_below_one_and_overflow_is_rejected(self):
        tiny = _dense({"bandwidth_gbs": 1, "dense_gb": 10})
        self.assertAlmostEqual(ceiling.decode_ceiling(tiny, 0, 1, 0, 1), 0.1)
        self.assertEqual(ceiling._format_rate(0.1, 9), "       <1")
        proc = _run(dict(tiny, spec=[{"drafts": 0, "accept": 1}], contexts=[0], concurrency=[1],
                         peak_tflops=1, mfu=0.5, active_params_b=1))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("<1", proc.stdout)
        self.assertNotIn("\n         0\n", proc.stdout)

        huge = _dense({"bandwidth_gbs": 1e308, "dense_gb": 1e-308, "lm_head_gb": 0})
        with self.assertRaisesRegex(ValueError, "not finite"):
            ceiling.decode_ceiling(huge, 0, 1, 0, 1)
        failed = _run(huge)
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(failed.stdout, "")
        self.assertIn("not finite", failed.stderr)

    def test_validation_rejects_non_positive_bandwidth_concurrency_and_accept(self):
        with self.assertRaisesRegex(ValueError, "bandwidth must be positive"):
            ceiling.decode_ceiling({"bandwidth_gbs": 0, "dense_gb": 1, "lm_head_gb": 0}, 0, 1, 0, 1)
        with self.assertRaisesRegex(ValueError, "bandwidth must be positive"):
            ceiling.decode_ceiling({"bandwidth_gbs": -5, "dense_gb": 1, "lm_head_gb": 0}, 0, 1, 0, 1)
        with self.assertRaisesRegex(ValueError, "concurrency must be an integer >= 1"):
            ceiling.decode_ceiling(_dense(), 0, 1, 0, 0)
        with self.assertRaisesRegex(ValueError, "concurrency must be an integer >= 1"):
            ceiling.decode_ceiling(_dense(), 0, 1, 0, -2)
        with self.assertRaisesRegex(ValueError, "accept must be between 1 and drafts\\+1"):
            ceiling.decode_ceiling(_dense(), 0, 0, 0, 1)
        with self.assertRaisesRegex(ValueError, "accept must be between 1 and drafts\\+1"):
            ceiling.decode_ceiling(_dense(), 0, -0.5, 0, 1)
        with self.assertRaisesRegex(ValueError, "concurrency must be an integer >= 1"):
            ceiling.validate(_dense({"concurrency": [1, 0]}))
        with self.assertRaisesRegex(ValueError, "accept must be between 1 and drafts\\+1"):
            ceiling.validate(_dense({"spec": [{"drafts": 1, "accept": -1}]}))
        with self.assertRaisesRegex(ValueError, "layer_visit_multiplier must be positive"):
            ceiling.validate(_dense({"layer_visit_multiplier": 0}))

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
        proc = _run(bad)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ceiling.py: bandwidth must be positive", proc.stderr)
        self.assertEqual(proc.stdout, "")

        bad["bandwidth_gbs"] = 100
        bad["concurrency"] = [0]
        proc = _run(bad)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("concurrency must be an integer >= 1", proc.stderr)
        self.assertEqual(proc.stdout, "")

        bad["concurrency"] = [1]
        bad["spec"] = [{"drafts": 2, "accept": 0}]
        proc = _run(bad)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("accept must be between 1 and drafts+1", proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_kv_cap_and_indexer_are_optional(self):
        plain = _dense({"kv_bytes_per_token": 1000, "dense_gb": 0})
        capped = _dense({"kv_bytes_per_token": 1000, "dense_gb": 0, "kv_cap_tokens": 2048})
        self.assertEqual(ceiling.step_bytes_gb(plain, 0, 100, 1), ceiling.step_bytes_gb(capped, 0, 100, 1))
        self.assertEqual(ceiling.step_bytes_gb(capped, 0, 100000, 1), ceiling.step_bytes_gb(capped, 0, 2048, 1))
        self.assertGreater(ceiling.step_bytes_gb(plain, 0, 100000, 1), ceiling.step_bytes_gb(capped, 0, 100000, 1))
        self.assertEqual(ceiling.decode_ceiling(_dense({"kv_cap_tokens": 2048}), 0, 1, 0, 1), ceiling.decode_ceiling(_dense(), 0, 1, 0, 1))

        attention = {
            "bandwidth_gbs": 100,
            "dense_gb": 1,
            "lm_head_gb": 0,
            "peak_tflops": 1,
            "mfu": 0.5,
            "active_params_b": 2,
            "attn_layers": 2,
            "attn_heads": 2,
            "head_dim": 2,
        }
        wide = dict(attention, attn_layers=10, attn_heads=16, head_dim=256)
        dense_rate = ceiling.prefill_ceiling(wide, 262144)
        sparse = dict(wide, kv_cap_tokens=2048, indexer_compress_ratio=4,
                      indexer_kv_heads=1, indexer_head_dim=128, indexer_n_heads=4)
        self.assertGreater(ceiling.prefill_ceiling(sparse, 262144), dense_rate)
        self.assertEqual(ceiling.prefill_ceiling(attention, 4096), ceiling.prefill_ceiling(dict(attention), 4096))
        short = dict(attention, kv_cap_tokens=2048)
        self.assertEqual(ceiling.prefill_ceiling(attention, 100), ceiling.prefill_ceiling(short, 100))

        indexed = dict(attention, kv_bytes_per_token=0, indexer_compress_ratio=4,
                       indexer_kv_heads=1, indexer_head_dim=128, indexer_n_heads=4)
        self.assertGreater(ceiling.step_bytes_gb(indexed, 0, 4096, 1), ceiling.step_bytes_gb(attention, 0, 4096, 1))
        with self.assertRaisesRegex(ValueError, "must be set together"):
            ceiling.validate(dict(attention, indexer_compress_ratio=4))
        with self.assertRaisesRegex(ValueError, "kv_cap_tokens must be an integer >= 1"):
            ceiling.validate(dict(attention, kv_cap_tokens=0))

    def test_ple_table_and_hc_count_do_not_change_the_visit_or_the_bytes(self):
        plain = _dense()
        marked = _dense({"ple_gb": 40, "ngram_table_gb": 12.8, "hc_count": 4})
        self.assertEqual(ceiling.layer_visit_multiplier(marked), 1.0)
        self.assertEqual(ceiling.step_bytes_gb(plain, 0, 0, 1), ceiling.step_bytes_gb(marked, 0, 0, 1))
        self.assertEqual(ceiling.decode_ceiling(plain, 0, 1, 0, 1), ceiling.decode_ceiling(marked, 0, 1, 0, 1))
        text = ceiling.render(marked)
        self.assertIn("PLE n-gram table excluded from dense_gb and experts_gb", text)
        self.assertIn("layer_visit_multiplier stays 1", text)
        self.assertNotIn("layer visit multiplier 4", text)
        with self.assertRaisesRegex(ValueError, "do not add it to dense_gb or experts_gb"):
            ceiling.validate(_dense({"count_ple_bytes": True, "ple_gb": 40}))
        warned = _dense({"hc_count": 4, "layer_visit_multiplier": 4})
        self.assertEqual(ceiling.layer_visit_multiplier(warned), 4.0)
        self.assertIn("hyper-connections are not loop visits", ceiling.render(warned))
        with self.assertRaisesRegex(ValueError, "hc_count must be an integer >= 1"):
            ceiling.validate(_dense({"hc_count": None}))

    def test_qwen4_example_keeps_dense_backward_compatibility(self):
        path = os.path.join(os.path.dirname(EXAMPLE), "ceiling-qwen4-35b-a3b.json")
        with open(path, encoding="utf-8") as handle:
            model = json.load(handle)
        ceiling.validate(model)
        self.assertEqual(ceiling.layer_visit_multiplier(model), 1.0)
        without = dict(model)
        without.pop("ple_gb", None)
        without.pop("ngram_table_gb", None)
        without.pop("hc_count", None)
        self.assertEqual(
            ceiling.step_bytes_gb(model, 0, 4096, 1),
            ceiling.step_bytes_gb(without, 0, 4096, 1))
        core = dict(model)
        for key in list(core):
            if key.startswith("indexer_"):
                core.pop(key)
        self.assertAlmostEqual(
            ceiling.step_bytes_gb(core, 0, 262144, 1),
            ceiling.step_bytes_gb(core, 0, core["kv_cap_tokens"], 1))
        self.assertGreater(
            ceiling.step_bytes_gb(model, 0, 262144, 1),
            ceiling.step_bytes_gb(model, 0, model["kv_cap_tokens"], 1))
        uncapped = dict(core)
        uncapped.pop("kv_cap_tokens")
        self.assertGreater(
            ceiling.step_bytes_gb(uncapped, 0, 262144, 1),
            ceiling.step_bytes_gb(core, 0, 262144, 1))
        text = ceiling.render(model)
        self.assertIn("KV: ", text)
        self.assertIn("KV cap: 2048 tokens", text)
        self.assertIn("excluded from dense_gb and experts_gb", text)
        self.assertIn("layer_visit_multiplier stays 1", text)
        self.assertAlmostEqual(model["lm_head_gb"], 0.381)

    def test_indexer_budget_aliases_kv_cap_and_layers_change_prefill(self):
        base = _dense({
            "kv_bytes_per_token": 20480,
            "attn_layers": 10,
            "attn_heads": 16,
            "head_dim": 256,
            "active_params_b": 3,
            "mfu": 0.5,
            "peak_tflops": 20,
            "indexer_compress_ratio": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_n_heads": 4,
        })
        capped = dict(base, kv_cap_tokens=2048)
        alias = dict(base, indexer_budget=2048)
        self.assertEqual(ceiling._kv_context(capped, 262144), 2048)
        self.assertEqual(ceiling._kv_context(alias, 262144), 2048)
        self.assertAlmostEqual(
            ceiling.step_bytes_gb(capped, 0, 262144, 1),
            ceiling.step_bytes_gb(alias, 0, 262144, 1))
        self.assertGreater(
            ceiling.step_bytes_gb(base, 0, 262144, 1),
            ceiling.step_bytes_gb(alias, 0, 262144, 1))
        ceiling.validate(dict(capped, indexer_budget=2048))
        with self.assertRaisesRegex(ValueError, "disagree"):
            ceiling.validate(dict(capped, indexer_budget=4096))
        wide = dict(capped, indexer_layers=10)
        narrow = dict(capped, indexer_layers=1)
        self.assertGreater(
            ceiling.prefill_ceiling(narrow, 262144),
            ceiling.prefill_ceiling(wide, 262144))
        text = ceiling.render(alias)
        self.assertIn("KV cap: 2048 tokens", text)
        self.assertIn("KV cap source: indexer_budget", text)
        self.assertNotIn("KV cap source: indexer_budget", ceiling.render(capped))


if __name__ == "__main__":
    unittest.main()
