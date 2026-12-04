#!/usr/bin/env python3
"""Theoretical ceilings for decode / prefill / KV from a small JSON of measured hardware and model sizes.

  python3 ceiling.py model.json

Aggregate decode tok/s is bandwidth_gbs * accept * n / step_bytes. Dense weights
and draft weights are read once per step for the whole batch. KV cache stays
per stream. accept is tokens emitted per stream per step and must satisfy
1 <= accept <= drafts + 1, with drafts an integer >= 0.

layer_visit_multiplier defaults to 1.0 when the key is omitted. It is executed
layer visits divided by physical layers:

  (unlooped_layers + looped_layers * loop_count) / physical_layers

Inkling 2 Mini runs a 12-layer core 3 times inside 24 physical layers, so
(12 + 12 * 3) / 24 = 2. dense_gb, experts_gb, and active_params_b are checkpoint
sizes; the multiplier is the only loop correction. It scales dense and
routed-expert bytes on decode, and both the linear active-parameter term and
the attention term on prefill. It does not scale the LM head, draft weights,
KV (unless kv_per_visit is true), or recurrent state (set state_visit_multiplier).
hc_count is a gated-residual stream count. It is not layer_visit_multiplier.
A missing multiplier stays 1 even when hc_count is set.

kv_cap_tokens, when set, caps the context used for the core KV term and replaces
the dense prefill attention span L/2 with min(L/2, cap). indexer_budget is that
same cap when kv_cap_tokens is omitted. Both set to different integers is an
error, so a checkpoint budget cannot silently leave the 256K step on dense KV.
The indexer fields (indexer_compress_ratio, indexer_kv_heads, indexer_head_dim,
indexer_n_heads) are optional and must be set together. They add a compressed
KV term and an indexer prefill term. indexer_layers, when set, is the layer
count for both; otherwise both use attn_layers. Omitting the four fields leaves
the dense formulas unchanged. Reported sizes are decimal GB (bytes / 1e9), the
same unit as bandwidth_gbs.

ple_gb and ngram_table_gb are printed and excluded from dense_gb and experts_gb.
count_ple_bytes or include_ple_in_dense set to true is an error: the n-gram
table is a row gather, not a full weight read.

routing "independent" (the default) unions top-k draws across every verify and
draft row. routing "shared" uses top_k / n_experts no matter the row count, for
streams that reuse one conversation's experts. max_decode_rows, when set, clamps
speculative rows to drafts=0 and accept=1 once concurrency reaches that cap.

Recurrent state defaults to 2 * recurrent_state_gb * (drafts + 1) bytes per
stream: a read and a write per verified token. Set recurrent_once_per_step when
an MTP head advances the target state once per engine step.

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
"""
import io
import json
import math
import sys

_SIZE_FIELDS = (
    "dense_gb",
    "experts_gb",
    "lm_head_gb",
    "kv_bytes_per_token",
    "recurrent_state_gb",
    "draft_layer_gb",
    "draft_head_gb",
)
_REQUIRED_SIZES = ("dense_gb", "lm_head_gb")
_ATTN_FIELDS = ("attn_layers", "attn_heads", "head_dim", "extra_flops_per_token")
_INDEXER_FIELDS = (
    "indexer_compress_ratio",
    "indexer_kv_heads",
    "indexer_head_dim",
    "indexer_n_heads",
)
_PLE_FIELDS = ("ple_gb", "ngram_table_gb")


def _require_positive(name, value):
    """Reject non-numeric, non-finite, or non-positive scalars with a stable message."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("%s must be positive, got %r" % (name, value))
    return float(value)


def _require_integral(name, value, minimum):
    """Accept an int, or an integral float such as 2.0, at or above minimum."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or isinstance(value, float) and (not math.isfinite(value) or not value.is_integer())
    ):
        raise ValueError("%s must be an integer >= %d, got %r" % (name, minimum, value))
    if value < minimum:
        raise ValueError("%s must be an integer >= %d, got %r" % (name, minimum, value))
    return int(value)


def _check_accept(drafts, accept):
    if (
        isinstance(accept, bool)
        or not isinstance(accept, (int, float))
        or not math.isfinite(accept)
        or not (1 <= accept <= drafts + 1)
    ):
        raise ValueError("accept must be between 1 and drafts+1, got %r (drafts=%r)" % (accept, drafts))
    return float(accept)


def _multiplier(m, name):
    """Positive finite visit factor. A missing key is 1.0; JSON null is an error."""
    if name not in m:
        return 1.0
    return _require_positive(name, m[name])


def layer_visit_multiplier(m):
    """How many times a looped model re-reads checkpoint dense and expert bytes.

    hc_count is not this number. A missing key stays 1.0.
    """
    return _multiplier(m, "layer_visit_multiplier")


def state_visit_multiplier(m):
    """Separate from layer_visit_multiplier so a weight ratio is not reused as a state ratio."""
    return _multiplier(m, "state_visit_multiplier")


def _check_size(m, name, required):
    if name not in m or m[name] is None:
        if required:
            raise ValueError("%s is required" % (name,))
        if name in m and m[name] is None:
            raise ValueError("%s must be a non-negative finite number, got None" % (name,))
        return
    value = m[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("%s must be a non-negative finite number, got %r" % (name, value))


def _spec_entries(m):
    if "spec" not in m:
        return [{"drafts": 0, "accept": 1.0}]
    return m["spec"]


def _entry_drafts_accept(entry):
    drafts = entry["drafts"] if "drafts" in entry else 0
    accept = entry["accept"] if "accept" in entry else 1.0
    drafts = _require_integral("drafts", drafts, 0)
    accept = _check_accept(drafts, accept)
    return drafts, accept


def _prefill_enabled(m):
    return "active_params_b" in m and m["active_params_b"] is not None


def _check_ple(m):
    """The n-gram table is not a dense or expert read. Recording it does not add it."""
    for name in ("count_ple_bytes", "include_ple_in_dense"):
        if name not in m:
            continue
        if m[name] is True:
            raise ValueError(
                "the PLE n-gram table is a row gather; do not add it to dense_gb or experts_gb")
        if m[name] is not False:
            raise ValueError("%s must be a boolean, got %r" % (name, m[name]))
    for name in _PLE_FIELDS:
        if name not in m:
            continue
        value = m[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("%s must be a non-negative finite number, got %r" % (name, value))


def _check_hc(m):
    """hc_count is gated-residual streams. It does not set layer_visit_multiplier."""
    if "hc_count" not in m:
        return
    if m["hc_count"] is None:
        raise ValueError("hc_count must be an integer >= 1, got None")
    _require_integral("hc_count", m["hc_count"], 1)


def _indexer(m):
    """Four indexer fields together, or none. Returns (ratio, kv_heads, head_dim, n_heads)."""
    present = [name for name in _INDEXER_FIELDS if name in m and m[name] is not None]
    for name in _INDEXER_FIELDS:
        if name in m and m[name] is None:
            raise ValueError("%s must be set together with the other indexer fields, got None" % (name,))
    if not present:
        return None
    if len(present) != len(_INDEXER_FIELDS):
        raise ValueError(
            "indexer_compress_ratio, indexer_kv_heads, indexer_head_dim, and "
            "indexer_n_heads must be set together")
    ratio = _require_integral("indexer_compress_ratio", m["indexer_compress_ratio"], 1)
    kv_heads = _require_positive("indexer_kv_heads", m["indexer_kv_heads"])
    head_dim = _require_positive("indexer_head_dim", m["indexer_head_dim"])
    n_heads = _require_positive("indexer_n_heads", m["indexer_n_heads"])
    return ratio, kv_heads, head_dim, n_heads


def _resolved_kv_cap(m):
    """Core KV cap. indexer_budget is the alias when kv_cap_tokens is omitted."""
    has_cap = "kv_cap_tokens" in m and m["kv_cap_tokens"] is not None
    has_budget = "indexer_budget" in m and m["indexer_budget"] is not None
    cap = _require_integral("kv_cap_tokens", m["kv_cap_tokens"], 1) if has_cap else None
    budget = _require_integral("indexer_budget", m["indexer_budget"], 1) if has_budget else None
    if cap is not None and budget is not None and cap != budget:
        raise ValueError(
            "kv_cap_tokens (%s) and indexer_budget (%s) disagree; set one or make them equal"
            % (cap, budget))
    if cap is not None:
        return cap
    return budget


def _indexer_layer_count(m):
    """Indexer layer count. Falls back to attn_layers when indexer_layers is omitted."""
    if "indexer_layers" in m and m["indexer_layers"] is not None:
        return m["indexer_layers"]
    return m.get("attn_layers", 0) or 0


def _kv_context(m, ctx):
    """Core KV context. A cap shrinks a long prompt and does not raise a short one."""
    cap = _resolved_kv_cap(m)
    if cap is None:
        return ctx
    if ctx < cap:
        return ctx
    return cap


def _indexer_kv_gb(m, ctx, kv_reads, visits):
    """Compressed indexer cache. Zero when the indexer fields are omitted."""
    spec = _indexer(m)
    if spec is None:
        return 0.0
    ratio, kv_heads, head_dim, _n_heads = spec
    layers = _indexer_layer_count(m)
    elem = m["indexer_elem_bytes"] if "indexer_elem_bytes" in m and m["indexer_elem_bytes"] is not None else 2
    bytes_per_token = layers * kv_heads * head_dim * elem / float(ratio)
    gb = bytes_per_token * ctx * kv_reads / 1e9
    if m.get("kv_per_visit"):
        gb *= visits
    return gb


def validate(m):
    """Check every input the report will read. Called before any row is printed."""
    if not isinstance(m, dict):
        raise ValueError("ceiling config must be a JSON object")
    if "bandwidth_gbs" not in m:
        raise ValueError("bandwidth must be positive, got %r" % (None,))
    _require_positive("bandwidth", m["bandwidth_gbs"])
    for name in _SIZE_FIELDS:
        _check_size(m, name, name in _REQUIRED_SIZES)
    experts = m["experts_gb"] if "experts_gb" in m and m["experts_gb"] is not None else 0
    if experts > 0:
        if "top_k" not in m or "n_experts" not in m or m["top_k"] is None or m["n_experts"] is None:
            raise ValueError("top_k and n_experts are required when experts_gb is positive")
        top_k = _require_positive("top_k", m["top_k"])
        n_experts = _require_positive("n_experts", m["n_experts"])
        if top_k > n_experts:
            raise ValueError("top_k must be <= n_experts, got top_k=%r n_experts=%r" % (m["top_k"], m["n_experts"]))
    if "routing" in m and m["routing"] not in ("independent", "shared"):
        raise ValueError("routing must be \"independent\" or \"shared\", got %r" % (m["routing"],))
    if "max_decode_rows" in m:
        _require_integral("max_decode_rows", m["max_decode_rows"], 1)
    concurrency = m["concurrency"] if "concurrency" in m else [1]
    if isinstance(concurrency, (str, bytes)) or not isinstance(concurrency, (list, tuple)):
        raise ValueError("concurrency must be a list of integers >= 1, got %r" % (concurrency,))
    for n in concurrency:
        _require_integral("concurrency", n, 1)
    spec = _spec_entries(m)
    if isinstance(spec, (str, bytes)) or not isinstance(spec, (list, tuple)):
        raise ValueError("spec must be a list of draft settings, got %r" % (spec,))
    for entry in spec:
        if not isinstance(entry, dict):
            raise ValueError("each spec entry must be an object, got %r" % (entry,))
        _entry_drafts_accept(entry)
    if "contexts" in m:
        contexts = m["contexts"]
        if isinstance(contexts, (str, bytes)) or not isinstance(contexts, (list, tuple)):
            raise ValueError("contexts must be a list of non-negative integers, got %r" % (contexts,))
        for ctx in contexts:
            _require_integral("context", ctx, 0)
    layer_visit_multiplier(m)
    state_visit_multiplier(m)
    _check_ple(m)
    _check_hc(m)
    _resolved_kv_cap(m)
    _indexer(m)
    if "indexer_layers" in m and m["indexer_layers"] is not None:
        _require_integral("indexer_layers", m["indexer_layers"], 0)
    if "indexer_elem_bytes" in m and m["indexer_elem_bytes"] is not None:
        _require_positive("indexer_elem_bytes", m["indexer_elem_bytes"])
    for name in ("kv_per_verify_row", "kv_per_visit", "recurrent_once_per_step"):
        if name in m and not isinstance(m[name], bool):
            raise ValueError("%s must be a boolean, got %r" % (name, m[name]))
    if _prefill_enabled(m):
        _check_size(m, "active_params_b", True)
        if "mfu" not in m:
            raise ValueError("mfu must be in (0, 1] when active_params_b is set, got None")
        mfu = m["mfu"]
        if isinstance(mfu, bool) or not isinstance(mfu, (int, float)) or not math.isfinite(mfu) or not (0 < mfu <= 1):
            raise ValueError("mfu must be in (0, 1], got %r" % (mfu,))
        if "peak_tflops" not in m:
            raise ValueError("peak_tflops must be positive when active_params_b is set, got None")
        _require_positive("peak_tflops", m["peak_tflops"])
        for name in _ATTN_FIELDS:
            _check_size(m, name, False)
    return m


def expert_union(m, rows):
    """Fraction of routed experts read for this step.

    independent: 1 - (1 - top_k/n_experts) ** rows, the default. shared: top_k/n_experts
    on every row, for streams that route like one conversation.
    """
    if not m.get("experts_gb"):
        return 0.0
    fraction = m["top_k"] / m["n_experts"]
    if m.get("routing", "independent") == "shared":
        return fraction
    return 1 - (1 - fraction) ** rows


def _clamp_spec(m, drafts, accept, n):
    """Force a no-draft row once concurrency reaches an engine row cap."""
    cap = m.get("max_decode_rows")
    if cap is not None and n >= cap and not (drafts == 0 and accept == 1):
        return 0, 1.0, True
    return drafts, accept, False


def step_bytes_gb(m, drafts, ctx=0, n=1):
    """GB moved per engine step serving `n` streams with `drafts` speculative tokens each.

    Dense and draft weights are once per step, shared by the batch. The expert term
    is the union across every verify and draft row unless routing is "shared".
    KV is per stream (one read, or one per verify row when kv_per_verify_row is set,
    and again per layer visit only when kv_per_visit is set). Recurrent state is per
    stream: a read and a write per verified token, unless recurrent_once_per_step.
    """
    visits = layer_visit_multiplier(m)
    rows = (drafts + 1) * n
    verify = visits * (m["dense_gb"] + m.get("experts_gb", 0) * expert_union(m, rows)) + m["lm_head_gb"]
    kv_reads = drafts + 1 if m.get("kv_per_verify_row") else 1
    kv_ctx = _kv_context(m, ctx)
    kv_gb = m.get("kv_bytes_per_token", 0) * kv_ctx * kv_reads / 1e9
    if m.get("kv_per_visit"):
        kv_gb *= visits
    kv_gb += _indexer_kv_gb(m, ctx, kv_reads, visits)
    state_tokens = 1 if m.get("recurrent_once_per_step") else (drafts + 1)
    state_gb = 2 * m.get("recurrent_state_gb", 0) * state_tokens * state_visit_multiplier(m)
    verify += n * (kv_gb + state_gb)
    draft_head = m["draft_head_gb"] if "draft_head_gb" in m else m["lm_head_gb"]
    draft = drafts * (m.get("draft_layer_gb", 0) + draft_head)
    return verify + draft


def decode_ceiling(m, drafts, accept, ctx=0, n=1):
    """Aggregate decode tok/s across `n` streams. Per-stream rate is this value divided by n."""
    validate(m)
    drafts = _require_integral("drafts", drafts, 0)
    accept = _check_accept(drafts, accept)
    n = _require_integral("concurrency", n, 1)
    ctx = _require_integral("context", ctx, 0)
    drafts, accept, _clamped = _clamp_spec(m, drafts, accept, n)
    bandwidth = _require_positive("bandwidth", m["bandwidth_gbs"])
    step = step_bytes_gb(m, drafts, ctx, n)
    if not math.isfinite(step) or step <= 0:
        raise ValueError("step bytes must be positive, got %r" % (step,))
    rate = bandwidth * accept * n / step
    if not math.isfinite(rate):
        raise ValueError("decode ceiling is not finite, got %r" % (rate,))
    return rate


def prefill_ceiling(m, L):
    """Practical prefill tok/s. Checkpoint FLOPs are multiplied by layer_visit_multiplier."""
    visits = layer_visit_multiplier(m)
    linear = 2 * m["active_params_b"] * 1e9 * visits
    cap = _resolved_kv_cap(m)
    if cap is not None:
        span = min(L / 2.0, float(cap))
    else:
        span = L / 2.0
    attn = 4 * m.get("attn_layers", 0) * m.get("attn_heads", 0) * m.get("head_dim", 0) * span * visits
    indexer = _indexer(m)
    indexer_flops = 0
    if indexer is not None:
        ratio, _kv_heads, head_dim, n_heads = indexer
        compressed = (L / float(ratio)) / 2.0
        indexer_flops = 4 * _indexer_layer_count(m) * n_heads * head_dim * compressed * visits
    extra = m.get("extra_flops_per_token", 0) or 0
    denom = linear + attn + indexer_flops + extra
    if not math.isfinite(denom) or denom <= 0:
        raise ValueError("prefill FLOPs must be positive, got %r" % (denom,))
    rate = m["mfu"] * m["peak_tflops"] * 1e12 / denom
    if not math.isfinite(rate):
        raise ValueError("prefill ceiling is not finite, got %r" % (rate,))
    return rate


def _format_rate(value, width):
    """Integer cells at and above 0.5 tok/s. Positive sub-0.5 cells stay visible as <1."""
    if not math.isfinite(value):
        raise ValueError("ceiling is not finite, got %r" % (value,))
    if value > 0 and value < 0.5:
        return format("<1", ">%d" % width)
    return format(value, "%d.0f" % width)


def _any_row_clamped(m, n, spec):
    for entry in spec:
        drafts, accept = _entry_drafts_accept(entry)
        _drafts, _accept, clamped = _clamp_spec(m, drafts, accept, n)
        if clamped:
            return True
    return False


def _write_report(m, out):
    validate(m)
    peak = m["peak_tflops"] if "peak_tflops" in m else "?"
    mfu = m["mfu"] if "mfu" in m else "?"
    print(f"bandwidth {m['bandwidth_gbs']} GB/s, peak {peak} TFLOPS, MFU {mfu}", file=out)
    visits = layer_visit_multiplier(m)
    if visits != 1.0:
        print(f"layer visit multiplier {visits:g} (checkpoint dense_gb, experts_gb, and prefill FLOPs)", file=out)
    if "hc_count" in m and m["hc_count"] is not None:
        hc = _require_integral("hc_count", m["hc_count"], 1)
        if "layer_visit_multiplier" not in m:
            print(
                "hc_count %d is gated residual streams, not layer visits; layer_visit_multiplier stays 1" % hc,
                file=out)
        elif visits == float(hc) and hc != 1:
            print(
                "warning: layer_visit_multiplier equals hc_count; hyper-connections are not loop visits",
                file=out)
    ple_notes = []
    for name in _PLE_FIELDS:
        if name in m and m[name] is not None:
            ple_notes.append("%s %.2f GB" % (name, m[name]))
    if ple_notes:
        print(
            "PLE n-gram table excluded from dense_gb and experts_gb (%s)" % ", ".join(ple_notes),
            file=out)
    if m.get("routing") == "shared":
        print("routing shared (expert fraction is top_k/n_experts for every row)", file=out)
    state_visits = state_visit_multiplier(m)
    if state_visits != 1.0:
        print(f"state visit multiplier {state_visits:g} (recurrent state)", file=out)
    if m.get("recurrent_once_per_step"):
        print("recurrent state counted once per step", file=out)
    spec = _spec_entries(m)
    contexts = m["contexts"] if "contexts" in m else [0]
    for n in m["concurrency"] if "concurrency" in m else [1]:
        print(f"\nDecode ceiling, concurrency {n} (aggregate tok/s):", file=out)
        if _any_row_clamped(m, n, spec):
            print(f"  drafting clamped to drafts=0 accept=1 because n >= max_decode_rows {m['max_decode_rows']}", file=out)
        print("  drafts accept" + "".join(f"{c // 1024:>8}K" for c in contexts), file=out)
        for entry in spec:
            drafts, accept = _entry_drafts_accept(entry)
            row = "".join(_format_rate(decode_ceiling(m, drafts, accept, c, n), 9) for c in contexts)
            print(f"  {drafts:>6} {accept:>6}{row}", file=out)
    if _prefill_enabled(m):
        print("\nPrefill ceiling (tok/s, practical):", file=out)
        prefill_contexts = m["contexts"] if "contexts" in m else [4096]
        for L in prefill_contexts:
            print(f"  {L // 1024:>4}K {_format_rate(prefill_ceiling(m, L), 8)}", file=out)
    if m.get("kv_bytes_per_token"):
        print("\nKV: {:.2f} GB per 256K-token stream".format(m["kv_bytes_per_token"] * 262144 / 1e9), file=out)
        cap = _resolved_kv_cap(m)
        if cap is not None:
            capped_gb = m["kv_bytes_per_token"] * cap / 1e9
            capped_mib = m["kv_bytes_per_token"] * cap / float(2 ** 20)
            print(
                "KV cap: %d tokens (%.3f GB, %.1f MiB of the core cache per stream)"
                % (cap, capped_gb, capped_mib),
                file=out)
            if ("kv_cap_tokens" not in m or m["kv_cap_tokens"] is None) and (
                    "indexer_budget" in m and m["indexer_budget"] is not None):
                print("KV cap source: indexer_budget", file=out)


def render(m):
    """Full report text. Nothing is written to stdout until this returns."""
    buffer = io.StringIO()
    _write_report(m, buffer)
    return buffer.getvalue()


def main(path):
    try:
        with open(path, encoding="utf-8") as handle:
            m = json.load(handle)
    except json.JSONDecodeError as exc:
        sys.exit("ceiling.py: %s" % (exc,))
    try:
        text = render(m)
    except (ValueError, KeyError, ZeroDivisionError, TypeError) as exc:
        sys.exit("ceiling.py: %s" % (exc,))
    sys.stdout.write(text)


if __name__ == "__main__":
    main(sys.argv[1]) if len(sys.argv) > 1 else sys.exit(__doc__)
