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

Looped (recurrent-depth) models read some of those weight bytes more than once per token. `ceiling.py` scales the dense weights and the routed-expert bytes by `layer_visit_multiplier` (default 1). The LM head, draft weights, KV, and recurrent state stay outside that multiplier. Set it from the model config: physical layers versus how many times the loop core runs. Inkling 2 Mini (`inkling2_loop`) has 24 physical layers and a 12-layer core that runs 3 times, so a token makes 48 visits and reads the dense and expert bytes about twice. On an RTX PRO 6000 that omission doubled the c1 ceiling (784 tok/s, about 390 tok/s once the visits were counted). Confirm the visit count before quoting a percent of ceiling. ([upstream PR #22](https://github.com/sybil-solutions/inference-optimisation-skill/pull/22))

With speculative decoding (k drafts, accepted length `a` tokens per step):

```
verify_bytes ≈ layer_visit_multiplier × (dense + expert_bytes × (1 − (1 − top_k/n_experts)^(k+1))) + lm_head
draft_bytes  ≈ k × (draft_layer_bytes + draft_lm_head_bytes)                         # prune the draft head!
bytes_per_emitted_token = (verify_bytes + draft_bytes) / a
c1_ceiling = measured_bandwidth / bytes_per_emitted_token
```

`ceiling.py` folds concurrency into one step total. Dense weights, the expert union, and draft weights are read once per step for all streams. KV and recurrent state stay per stream:

```
expert_union = 1 − (1 − top_k / n_experts) ^ ((k + 1) × N)    # 0 when the model is dense
weight_bytes = layer_visit_multiplier × (dense + expert_bytes × expert_union) + lm_head
draft_bytes  = k × (draft_layer_bytes + draft_lm_head_bytes)   # once per step, not once per stream
state_bytes  = N × (kv_bytes_per_token × context + recurrent_state_bytes)
step_bytes   = weight_bytes + draft_bytes + state_bytes
aggregate    = measured_bandwidth × a × N / step_bytes
```

The aggregate grows almost linearly with N until the expert union and per-stream KV dominate. Two separate bugs in the original script each move this number the wrong way, and they partly cancel: a trailing `× N` on a rate that is already the aggregate, and draft weights multiplied by N. The harness applies both corrections together ([upstream issues #1](https://github.com/sybil-solutions/inference-optimisation-skill/issues/1) and [#30](https://github.com/sybil-solutions/inference-optimisation-skill/issues/30), formula from [PR #4](https://github.com/sybil-solutions/inference-optimisation-skill/pull/4)). On the bundled B390 file, c1 with no drafts at 4K stays 68 tok/s. The corrected c4 row at 4K is about 142 tok/s with no drafts and about 174 tok/s with 2 drafts at accept 2.5. The original script printed 567 and 648 for those two cells.

Rows of one conversation share most of their experts, so with many drafts the independent-union formula can sit below what you measure. When it does, report the no-draft row as the bound.

## Prefill (compute bound)

```
flops_per_token ≈ 2 × active_linear_params
                + 4 × n_full_attn_layers × n_heads × head_dim × position   (causal: average position = L/2)
                + linear-attention / SSM terms
prefill_ceiling(L) ≈ 0.5 × measured_peak_flops / mean_flops_per_token(L)
```

Int8/FP8 tensor cores double the peak for the parts that use them. For MoE, small per-expert row counts at a given chunk size lower GEMM efficiency; that is usually the biggest gap.

Spec-sheet FP4/FP8 peaks often assume 2:4 structured sparsity. Dense prompt-processing GEMMs then see about half. Use a measured dense GEMM at that precision, or the dense figure. On the same RTX PRO 6000 as the loop example above, the sparse peak plus the physical (not looped) active-parameter count put the 32K prefill ceiling at 99K tok/s; the corrected figure was about 34K, against 16.4K measured. Apple Silicon ceilings still come from a measured GEMM on that Mac. A sparse NVIDIA peak does not transfer. ([upstream PR #22](https://github.com/sybil-solutions/inference-optimisation-skill/pull/22))

Engines cap the rows in one decode step. If the cap is R rows and there are N streams, each stream gets about R/N rows, so drafting stops when N reaches R. Check the server log for tokens kept per step versus concurrency (the Basalt engine on that RTX PRO 6000 box compiled `kDecodeRows = 8`, and at 8 streams every request kept exactly 1.0 token per step). Above that point, model cN with no drafts. The same check belongs in an OMLX or llama.cpp log.

A wall-clock step that matches `step_bytes / bandwidth` does not by itself prove the kernel is bandwidth-bound. On an RTX 3090, 16.7 ms/token matched 13.6 GB ÷ 845 GB/s to about 4%, while memory utilisation read 30% at 92% GPU and 232 W, against 306 W for prefill. Prefer DRAM byte counters over a matching quotient. ([upstream PR #29](https://github.com/sybil-solutions/inference-optimisation-skill/pull/29))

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
| 1 MTP draft, full draft head, a = 1.85 | 1.38 | 83 tok/s |
| 1 draft, pruned 32K-token draft head | 1.19 | 97 tok/s |
| 2 drafts, a ≈ 2.5 | 1.11 | ~103 tok/s |

The pruned draft head, about 8× fewer head bytes, was worth more than an extra draft.

**What happened in practice:**

- **c1 decode:** it reached ~53 tok/s, about 55% of the ceiling. The model's MTP head accepted only ~14% at depth 2, so the 2-draft row was unreachable. The remaining gap was the quantized GEMV kernels, at ~76 GB/s effective in the verify graph.
- **Prefill:** about 670 tok/s practical at 256K versus 628 achieved. Long-context prefill was close to its ceiling.
- **KV cache:** FP8 KV is 10,240 B/token, so 2.7 GB per 256K stream. Four full-length streams fit in about 11 GB under a 46 GiB cap.

`scripts/ceiling.py` does this arithmetic from a small JSON of component sizes. `layer_visit_multiplier` is optional and defaults to 1, which is the right value for the Ornith example above (it is not a looped model). The c1 rows of that example are unchanged by the concurrency correction, which is why a c1-only check used to look right.
