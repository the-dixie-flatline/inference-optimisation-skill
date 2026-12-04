#!/usr/bin/env python3
"""Theoretical ceilings for decode / prefill / KV from a small JSON of measured hardware and model sizes.

  python3 ceiling.py model.json

Aggregate decode tok/s is bandwidth_gbs * accept * n / step_bytes. Dense weights
and draft weights are read once per step for the whole batch. KV cache and
recurrent state stay per stream. Optional layer_visit_multiplier (default 1.0)
scales dense and routed-expert bytes for looped MoE models such as inkling2_loop.

Example model.json (Ornith-1.5-35B-A3B EXL3 4bpw on an Arc B390 iGPU; sizes in GB from the checkpoint):
{
  "bandwidth_gbs": 115, "peak_tflops": 36, "mfu": 0.5,
  "dense_gb": 0.758, "experts_gb": 16.26, "top_k": 8, "n_experts": 256, "lm_head_gb": 0.382,
  "active_params_b": 2.43, "attn_layers": 10, "attn_heads": 16, "head_dim": 256,
  "kv_bytes_per_token": 10240, "draft_layer_gb": 0.03, "draft_head_gb": 0.05,
  "spec": [{"drafts": 0, "accept": 1.0}, {"drafts": 1, "accept": 1.74}, {"drafts": 2, "accept": 2.5}],
  "contexts": [4096, 32768, 131072, 262144], "concurrency": [1, 4]
}
Dense models: set experts_gb to 0. draft_head_gb is the draft LM head as read per draft step (prune it!).
layer_visit_multiplier defaults to 1.0 when omitted, so existing JSON files stay valid.
recurrent_state_gb is SSM/GDN state per stream; each step counts a read and a write.
"""
import json
import math
import sys


def _require_positive(name, value):
    """Reject non-numeric, non-finite, or non-positive scalars with a stable message."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("%s must be positive, got %r" % (name, value))
    return float(value)


def layer_visit_multiplier(m):
    """How many times a looped model re-reads dense and expert bytes. 1.0 means once."""
    if "layer_visit_multiplier" not in m or m["layer_visit_multiplier"] is None:
        return 1.0
    return _require_positive("layer_visit_multiplier", m["layer_visit_multiplier"])


def validate(m):
    """Check the inputs the decode ceiling divides by, before any row is printed."""
    if not isinstance(m, dict):
        raise ValueError("ceiling config must be a JSON object")
    if "bandwidth_gbs" not in m:
        raise ValueError("bandwidth must be positive, got %r" % (None,))
    _require_positive("bandwidth", m["bandwidth_gbs"])
    concurrency = m.get("concurrency", [1])
    if isinstance(concurrency, (str, bytes)) or not isinstance(concurrency, (list, tuple)):
        raise ValueError("concurrency must be a list of positive counts, got %r" % (concurrency,))
    for n in concurrency:
        _require_positive("concurrency", n)
    spec = m.get("spec", [{"drafts": 0, "accept": 1.0}])
    if isinstance(spec, (str, bytes)) or not isinstance(spec, (list, tuple)):
        raise ValueError("spec must be a list of draft settings, got %r" % (spec,))
    for entry in spec:
        if not isinstance(entry, dict):
            raise ValueError("each spec entry must be an object, got %r" % (entry,))
        _require_positive("accept", entry.get("accept", 1.0))
    layer_visit_multiplier(m)
    return m


def expert_union(m, rows):
    """Fraction of routed experts touched by `rows` independent top-k routings."""
    if not m.get("experts_gb"):
        return 0.0
    return 1 - (1 - m["top_k"] / m["n_experts"]) ** rows


def step_bytes_gb(m, drafts, ctx=0, n=1):
    """GB moved per engine step serving `n` streams with `drafts` speculative tokens each.

    Dense and draft weights are once per step, shared by the batch. The expert term
    is the union across every verify and draft row. KV and recurrent state are per
    stream (recurrent state is read and written, so it is counted twice).
    layer_visit_multiplier applies only to dense and routed-expert bytes.
    """
    visits = layer_visit_multiplier(m)
    rows = (drafts + 1) * n
    verify = visits * (m["dense_gb"] + m.get("experts_gb", 0) * expert_union(m, rows)) + m["lm_head_gb"]
    kv_reads = drafts + 1 if m.get("kv_per_verify_row") else 1
    verify += n * (
        m.get("kv_bytes_per_token", 0) * ctx * kv_reads / 1e9
        + 2 * m.get("recurrent_state_gb", 0)
    )
    draft_head = m["draft_head_gb"] if "draft_head_gb" in m else m["lm_head_gb"]
    draft = drafts * (m.get("draft_layer_gb", 0) + draft_head)
    return verify + draft


def decode_ceiling(m, drafts, accept, ctx=0, n=1):
    """Aggregate decode tok/s across `n` streams. Per-stream rate is this value divided by n."""
    bandwidth = _require_positive("bandwidth", m["bandwidth_gbs"])
    accept = _require_positive("accept", accept)
    n = _require_positive("concurrency", n)
    if isinstance(drafts, bool) or not isinstance(drafts, (int, float)) or drafts < 0:
        raise ValueError("drafts must be >= 0, got %r" % (drafts,))
    if isinstance(ctx, bool) or not isinstance(ctx, (int, float)) or ctx < 0:
        raise ValueError("context must be >= 0, got %r" % (ctx,))
    step = step_bytes_gb(m, drafts, ctx, n)
    if not math.isfinite(step) or step <= 0:
        raise ValueError("step bytes must be positive, got %r" % (step,))
    return bandwidth * accept * n / step


def prefill_ceiling(m, L):
    linear = 2 * m["active_params_b"] * 1e9
    attn = 4 * m.get("attn_layers", 0) * m.get("attn_heads", 0) * m.get("head_dim", 0) * (L / 2)
    return m["mfu"] * m["peak_tflops"] * 1e12 / (linear + attn + m.get("extra_flops_per_token", 0))


def _report(m):
    validate(m)
    print(f"bandwidth {m['bandwidth_gbs']} GB/s, peak {m['peak_tflops']} TFLOPS, MFU {m['mfu']}")
    visits = layer_visit_multiplier(m)
    if visits != 1.0:
        print(f"layer visit multiplier {visits:g} (dense and routed-expert bytes)")
    for n in m.get("concurrency", [1]):
        print(f"\nDecode ceiling, concurrency {n} (aggregate tok/s):")
        print("  drafts accept" + "".join(f"{c // 1024:>8}K" for c in m.get("contexts", [0])))
        for s in m.get("spec", [{"drafts": 0, "accept": 1.0}]):
            row = "".join(f"{decode_ceiling(m, s['drafts'], s['accept'], c, n):9.0f}" for c in m.get("contexts", [0]))
            print(f"  {s['drafts']:>6} {s['accept']:>6}{row}")
    print("\nPrefill ceiling (tok/s, practical):")
    for L in m.get("contexts", [4096]):
        print(f"  {L // 1024:>4}K {prefill_ceiling(m, L):8.0f}")
    if m.get("kv_bytes_per_token"):
        print("\nKV: {:.2f} GB per 256K-token stream".format(m["kv_bytes_per_token"] * 262144 / 1e9))


def main(path):
    try:
        with open(path, encoding="utf-8") as handle:
            m = json.load(handle)
    except json.JSONDecodeError as exc:
        sys.exit("ceiling.py: %s" % (exc,))
    try:
        _report(m)
    except ValueError as exc:
        sys.exit("ceiling.py: %s" % (exc,))


if __name__ == "__main__":
    main(sys.argv[1]) if len(sys.argv) > 1 else sys.exit(__doc__)
