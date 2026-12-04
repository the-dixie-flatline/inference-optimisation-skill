# Computing theoretical ceilings

Measure the hardware; don't trust the spec sheet. A device-to-device copy of a large buffer gives realistic bandwidth. A large square FP16/BF16 GEMM (4096³ and 8192³) gives realistic compute; the larger one shows thermal and clock drop. Practical ceilings below assume about 100% of *measured* bandwidth and about 50% of measured peak FLOPs.

## Decode (memory bound)

Bytes read per target forward at short context:

```
B_target = dense_weight_bytes                    # attention / linear-attention, shared experts, router, norms
         + expert_bytes × (top_k / n_experts)    # MoE: only routed experts are read
         + lm_head_bytes                         # often 10–25% of the total on large vocabularies!
         + kv_bytes_per_token × context          # grows with context; dominates at long context
         + recurrent_state_bytes × 2             # SSM / GDN state read + write, if hybrid
```

Use the checkpoint's tensor sizes, which already include quantization. Don't use parameter count × bits.

The arithmetic below is `ceiling.py` on `main` ([the-dixie-flatline/inference-optimisation-skill#1](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/1), harness `5ea66653dc46dd8e0bfa8654b0d234dec8c2b051`, merge `672095f4b497b601e631c576556a6f306a6665e4`). Upstream `fda968e` printed the old c4 numbers quoted below. This tree prints the corrected table.

Looped (recurrent-depth) models read some of those weight bytes more than once per token. `layer_visit_multiplier` defaults to 1.0 when the key is omitted. JSON null is an error. Set it from the model config:

```
(unlooped_layers + looped_layers × loop_count) / physical_layers
```

Inkling 2 Mini (`inkling2_loop`) is `(12 + 12 × 3) / 24 = 2`: 24 physical layers, a 12-layer core that runs 3 times, 48 visits, twice the dense and expert bytes. The multiplier scales dense weights and the routed-expert term on decode, and both the linear active-parameter term and the attention term on prefill. It does not scale the LM head, draft weights, KV (unless `kv_per_visit`), recurrent state (use `state_visit_multiplier`), or `extra_flops_per_token`. On an RTX PRO 6000, leaving the multiplier off doubled the c1 ceiling (784 tok/s, about 390 tok/s once the visits were counted). Confirm the visit count before quoting a percent of ceiling. ([sybil-solutions/inference-optimisation-skill#22](https://github.com/sybil-solutions/inference-optimisation-skill/pull/22))

`ceiling.py` folds concurrency into one step total. Dense weights and draft weights are read once per step for the whole batch. KV and recurrent state stay per stream:

```
rows         = (drafts + 1) × N
visits       = layer_visit_multiplier
expert_union = 0                                              # no experts
               top_k / n_experts                              # routing "shared"
               1 − (1 − top_k / n_experts) ^ rows             # routing "independent" (default)
verify       = visits × (dense + expert_bytes × expert_union) + lm_head
kv_reads     = drafts + 1                                     # when kv_per_verify_row is set; otherwise 1
kv           = kv_bytes_per_token × context × kv_reads
kv           = kv × visits                                    # only when kv_per_visit is set
state_tokens = 1                                              # when recurrent_once_per_step is set
               drafts + 1                                     # otherwise: one read+write per verified token
state        = 2 × recurrent_state_bytes × state_tokens × state_visit_multiplier
step_bytes   = verify + N × (kv + state) + drafts × (draft_layer_bytes + draft_lm_head_bytes)
aggregate    = measured_bandwidth × accepted_length × N / step_bytes
```

`accepted_length` has to satisfy `1 <= accepted_length <= drafts + 1`. A missing `draft_head` key uses the target LM head. `recurrent_state_gb` defaults to 0 and `state_visit_multiplier` defaults to 1. In the JSON, weight and state sizes are GB (`dense_gb`, `experts_gb`, `lm_head_gb`, `draft_layer_gb`, `draft_head_gb`, `recurrent_state_gb`) and `kv_bytes_per_token` is bytes. The script divides the KV term by 1e9 before adding it to the GB step. The identity above is that arithmetic with a shared unit. `routing: "shared"` is the union for streams that reuse one conversation's experts: `top_k / n_experts` no matter how many rows there are. The default `"independent"` union grows with `(drafts + 1) × N`.

`max_decode_rows`, when set, clamps that concurrency to `drafts = 0` and `accepted_length = 1` once N reaches the cap, and the report says so. A row that is already no-draft is left alone.

The aggregate grows almost linearly with N until the expert union and per-stream KV dominate. Two separate bugs in the original script each move this number the wrong way, and they partly cancel: a trailing `× N` on a rate that is already the aggregate, and draft weights multiplied by N. `ceiling.py` applies both corrections, plus the visit, routing, KV, and recurrent knobs above ([sybil-solutions/inference-optimisation-skill#1](https://github.com/sybil-solutions/inference-optimisation-skill/issues/1) and [sybil-solutions/inference-optimisation-skill#30](https://github.com/sybil-solutions/inference-optimisation-skill/issues/30); the step formula started in [sybil-solutions/inference-optimisation-skill#4](https://github.com/sybil-solutions/inference-optimisation-skill/pull/4)).

Running `ceiling.py` on `examples/ceiling-ornith-b390.json` prints:

```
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
```

Upstream `fda968e` printed 567, 607, and 648 for the three c4 cells at 4K. This tree prints 142, 159, and 174. c1 at 4K is 68 / 88 / 102. The 83 tok/s figure in the worked example below is a hand calculation at accept 1.85. It is not the JSON row: that row's accept is 1.74, and the script prints 88. The hand row "2 drafts, a ≈ 2.5, ~103 tok/s" is the same c1 4K cell the script prints as 102.

Rows of one conversation share most of their experts, so with many drafts the independent-union formula can sit below what you measure. When it does, set `routing` to `"shared"` or report the no-draft row as the bound.

## Prefill (compute bound)

```
visits            = layer_visit_multiplier
linear            = 2 × active_params × visits
attn              = 4 × n_full_attn_layers × n_heads × head_dim × (L / 2) × visits
extra             = extra_flops_per_token          # not multiplied by visits
prefill_ceiling(L) = mfu × measured_peak_flops / (linear + attn + extra)
```

`mfu` in the bundled examples is 0.5. Int8/FP8 tensor cores double the peak for the parts that use them. For MoE, small per-expert row counts at a given chunk size lower GEMM efficiency; that is usually the biggest gap.

Spec-sheet FP4/FP8 peaks often assume 2:4 structured sparsity. Dense prompt-processing GEMMs then see about half. Use a measured dense GEMM at that precision, or the dense figure. On the same RTX PRO 6000 as the loop example above, the sparse peak plus the physical (not looped) active-parameter count put the 32K prefill ceiling at 99K tok/s; the corrected figure was about 34K, against 16.4K measured. Apple Silicon ceilings still come from a measured GEMM on that Mac. A sparse NVIDIA peak does not transfer. ([sybil-solutions/inference-optimisation-skill#22](https://github.com/sybil-solutions/inference-optimisation-skill/pull/22))

Engines cap the rows in one decode step. If the cap is R rows and there are N streams, each stream gets about R/N rows, so drafting stops when N reaches R. Set `max_decode_rows` to that cap: once N reaches it, `ceiling.py` clamps the row to `drafts = 0` and `accepted_length = 1`. Check the server log for tokens kept per step versus concurrency (the Basalt engine on that RTX PRO 6000 box compiled `kDecodeRows = 8`, and at 8 streams every request kept exactly 1.0 token per step). The same check belongs in an OMLX or llama.cpp log.

A wall-clock step that matches `step_bytes / bandwidth` does not by itself prove the kernel is bandwidth-bound. On an RTX 3090, 16.7 ms/token matched 13.6 GB ÷ 845 GB/s to about 4%, while memory utilisation read 30% at 92% GPU and 232 W, against 306 W for prefill. Prefer DRAM byte counters over a matching quotient. ([sybil-solutions/inference-optimisation-skill#29](https://github.com/sybil-solutions/inference-optimisation-skill/pull/29))

## TTFT, startup, KV

- **Short-prompt TTFT floor:** one forward pass (bytes ÷ bandwidth) plus tokenize and schedule. That is typically 30–60 ms on a laptop and a few ms on datacenter GPUs.
- **Startup floor:** weight bytes ÷ disk or page-cache speed, plus allocation. That is about 10 s when kernel JIT, autotune and graph-capture caches persist.
- **KV:** `bytes/token = n_kv_layers × 2 × n_kv_heads × head_dim × bytes_per_elem` (+ the draft layer's own KV). Then `max_full_length_streams = (memory_cap − weights − state − runtime) / (bytes/token × context)`.

## Worked example: Ornith-1.5-35B-A3B (Qwen3.5-MoE hybrid), EXL3 4 bpw, Intel Arc B390 iGPU

**Hardware (measured):**
- 115 GB/s copy bandwidth on 64 GB of LPDDR5X (153.6 GB/s spec).
- 35.8 TFLOPS FP16 at 4096³, dropping to 20 at 8192³.

**Model:** 40 layers: 30 GDN linear-attention plus 10 full-attention. 256 experts, top-8.

| Component | GB / target token |
|---|---:|
| Routed experts: 16.26 GB × 8/256 | 0.508 |
| Dense: GDN 0.515 + full attention 0.137 + shared expert 0.064 + router 0.042 | 0.758 |
| LM head (6-bit, 248K vocab) | 0.382 |
| **Total** | **1.648** |

**Single-user decode ceilings (practical, at 115 GB/s):**

| Mode | GB per emitted token | Ceiling |
|---|---:|---:|
| No speculation | 1.68 | 68 tok/s |
| 1 MTP draft, full draft head, a = 1.85 (hand calc, not the JSON) | 1.38 | 83 tok/s |
| 1 draft, pruned 32K-token draft head | 1.19 | 97 tok/s |
| 2 drafts, a ≈ 2.5 | 1.11 | ~103 tok/s |

The pruned draft head, about 8× fewer head bytes, was worth more than an extra draft.

**What happened in practice:**

- **c1 decode:** it reached ~53 tok/s, about 55% of the ceiling. The model's MTP head accepted only ~14% at depth 2, so the 2-draft row was unreachable. The remaining gap was the quantized GEMV kernels, at ~76 GB/s effective in the verify graph.
- **Prefill:** about 670 tok/s practical at 256K versus 628 achieved. Long-context prefill was close to its ceiling.
- **KV cache:** FP8 KV is 10,240 B/token, so 2.7 GB per 256K stream. Four full-length streams fit in about 11 GB under a 46 GiB cap.

`examples/ceiling-ornith-b390.json` is the input for the printed table above. `layer_visit_multiplier` is omitted there, so it is 1, which is right for Ornith (it is not a looped model). The c1 no-draft cell at 4K is 68 in both upstream `fda968e` and this tree, which is why a c1-only check used to look right. The 83 tok/s row in the hand table uses accept 1.85. The JSON's 1-draft accept is 1.74, and the script prints 88 for that cell.

## Qwen4-35B-A3B (QSA, not a dense KV line)

`examples/ceiling-qwen4-35b-a3b.json` is a worked input, not a measured M4 Max ceiling. `bandwidth_gbs` 400 and `peak_tflops` 20 are placeholders. Replace them with a chained Metal copy and a measured GEMM before quoting tok/s. The printed rates are the arithmetic on those placeholders.

What the file is encoding:

- Active weights are the ~3B (`dense_gb` plus top-8 of 256 experts plus the LM head). The 35B total and the 20B PLE table are not that read. `ple_gb` is recorded and excluded from `dense_gb` and `experts_gb`. `count_ple_bytes: true` is an error.
- `hc_count` 4 is gated residual streams. `layer_visit_multiplier` stays 1. Setting the multiplier equal to `hc_count` prints a warning and does not silently rewrite it.
- Core KV is `10 × 2 × 2 × 256 × 2 = 20480` bytes/token, then `kv_cap_tokens` 2048. A longer context does not grow that core term. The uncapped "per 256K" line stays in the report so a dense model is unchanged; the cap line is extra.
- The indexer (`compress_ratio` 4, 1 KV head, head dim 128, 4 query heads) adds a compressed cache that still grows with context, and a prefill term on `L / ratio`. `indexer_layers`, when set, is the layer count for that KV term and those FLOPs; otherwise both use `attn_layers`. Omit the four indexer keys and the prefill formula is the dense `L / 2` span.
- GDN state `recurrent_state_gb` 0.06 is an architecture estimate (~60 MiB), not a measured allocation. `routing` is `shared` for one conversation. Draft bytes are the MTP block, not a DSpark head.
- DSpark is not Qwen4. DeepSeek DSA `index_cache_freq` is not QSA. The ceiling key is `kv_cap_tokens`. A checkpoint `indexer_budget` of 2048 is the same cap: `ceiling.py` uses it when `kv_cap_tokens` is omitted, and errors when both are set to different integers. Setting only `indexer_budget` does not leave the 256K step on dense KV. Report sizes are decimal GB (bytes / 1e9), the same unit as `bandwidth_gbs`. `lm_head_gb` in the Qwen example is 0.381 decimal GB (248320 × 2048 × 6 / 8 bytes), not the 0.356 GiB figure.
