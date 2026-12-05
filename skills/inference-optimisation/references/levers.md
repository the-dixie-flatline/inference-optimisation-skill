# Levers, by area, with measured evidence

Each lever is tagged:

- **[G]**: general.
- **[S: stack]**: seen on one stack; check whether it applies to yours.

The numbers come from real hill-climbs (see the README's results). Use them as priors, not promises.

## Startup and TTFT

- **[G] Persist every JIT, compile and autotune cache across restarts:** the SYCL/NEO/Triton/Inductor caches, the DeepGEMM cache and `~/.cache`.
  - Arc B390 / SGLang: 113 s → 43 s.
  - 4× RTX PRO 6000 / vLLM: about 22 min → 7 min on later starts.
- **[S: vLLM] mmap weight loading ran at about 60 MB/s on some filesystems:** 26 min for 27 GB. `--safetensors-load-strategy eager` brought it down to seconds.
- **[G] Use one compile worker** (`TORCHINDUCTOR_COMPILE_THREADS=1`) on memory-tight machines. Compile workers held about 6 GiB of transient memory.
- **[G] TTFT for short prompts is mostly scheduling and one forward pass.** Look at tokenizer, chat-template and sampler overheads before kernels.

## Decode

- **[S: CUDA, XPU] Decode graph capture is the first decode lever on those backends.** The evidence is CUDA and XPU graph capture. Apple Silicon / Metal runs do not have a CUDA graph or an XPU graph to turn on. On Metal, start with the engine, a ceiling that includes `layer_visit_multiplier`, and the measured Metal pool (`gotchas.md`).
  - Arc Pro B70: 14.4 → 28.4 tok/s.
  - SGLang XPU: 16 → 32 tok/s.
  - vLLM INT4: 11 → 27 tok/s.
- **[G] Speculative decoding, measured per step.**
  - **Prune the draft LM head's vocabulary** to the most-used blocks. The target still verifies against the full vocabulary, so output is unchanged.
    - B70 / vLLM: c1 37.9 → 48.2 (+27%), with 512 of 1,940 blocks (98.6% coverage).
    - B390 / SGLang: +14%, with 256 blocks.
  - **The best draft length depends on concurrency, context, and the workload.** Sweep fresh prose, copy-from-context or code edits, and replayed agent turns separately. One depth does not win all three.
    - B70: k=4 won at c1, k=3 at c4, k=2 at c16 (+11%, because more streams fit).
    - B390 at 128K: 1 draft ran 29.6 tok/s vs 15.5 for 3 drafts, although 3 drafts won at short context.
    - Arete-27B on 2× RTX 3060, llama.cpp: copy-from-context edits gained at 4–5 drafts (5 drafts +15% at 3K and +22% at 100K versus 3). Replayed agent turns sat near 3 drafts (4 drafts +2.6%, 95% CI −3.8% to +9.6%; 5 drafts −1.9%). Those counts stay on that box. ([sybil-solutions/inference-optimisation-skill#19](https://github.com/sybil-solutions/inference-optimisation-skill/pull/19))
  - **Some MTP heads are weak beyond depth 1.** Ornith-1.5 accepted ~14% at depth 2, so its best was one draft. Measure acceptance per depth.
  - **Speculation can lose on a bandwidth-poor device, a wide expert union, or a hard prompt. It can also win on the same chip family.** An unnamed line, "Apple M4: 6.35 → 3.25 tok/s with 3 MTP drafts," has no model, quant, engine, or context, and it does not steer the sweep.
    - Apple M4 Max, 128 GiB unified memory, single user, llama.cpp b12359, Qwen3.8-27B Q8_0, F16 Pi LoRA, 65,536 context, decode probes capped at 80 tokens: median short decode 15.29 → 33.13 tok/s at MTP depth 3 (matching Q4_0 draft). Pi edits 3/3, wall time 10.67 s → 6.31 s. Both arms recovered 3 planted codes at 16K and 61K. Fresh first-visible latency rose about 3–4% (cached 4K follow-up 0.29 s vs 0.30 s). The interleaved screen was 15.41 / 33.45 / 15.32 tok/s, and depth 3 missed that screen's 3% fresh-prefill tolerance by 0.01 percentage point. The decode win is real. It is not an unqualified doubling, and the screen is the counterexample to treating the 3% regression rule as already satisfied. ([sybil-solutions/inference-optimisation-skill#8](https://github.com/sybil-solutions/inference-optimisation-skill/pull/8))
    - Apple M1 Pro (168.6 GB/s): MoE `Groot-19B` MTP accepted 79–91% and still went 34.9 → 31.6 tok/s, because verifying 2 tokens widens the routed-expert union. Dense `Gemma 4 12B` on the same chip gained 18.0 → 20.8 tok/s (+15.6%). ([sybil-solutions/inference-optimisation-skill#35](https://github.com/sybil-solutions/inference-optimisation-skill/pull/35))
    - llama.cpp MTP on hard prompts: 36.7 vs 45.4 without it.
    - **[S: mlx-serve / Apple Metal]** Disabling tree verification (`MLX_SERVE_INKLING2_TREE=0`, plain chain) gained +5.8% single-stream greedy on an M5 Max `Inkling-2-Mini` (123.6 → 130.7 tok/s). `--no-mtp` on 284B `DeepSeek-V4-Flash` gained +10.5% (39.4 → 43.1 tok/s) by freeing 3.6 GiB of mmap, so prefill chunks stayed at 8,192 instead of halving to 4,096. ([sybil-solutions/inference-optimisation-skill#35](https://github.com/sybil-solutions/inference-optimisation-skill/pull/35))
  - **Verify must use decode-style attention.** Sending k-query verifies to the prefill kernel made step time grow 3.5 ms per 1K tokens of context (47 → 104 ms at 16K). Running each verify row as a decode query: SGLang B70 c1 went 75.7 (vLLM) → 82.6 tok/s.
  - **Keep sampling on the GPU.** A CPU sampler added about 3 ms per step: +10% c1 on B390 when moved to the GPU.
- **[G] Use fewer bytes per weight when bandwidth-bound.** Pick a quant format the hardware decodes natively. On an RTX 3090, AWQ-INT4 beat FP8 because Ampere has no FP8 units. A dtype the GPU cannot execute is a dequant cost: 61.7% NVFP4 on that `sm_86` card ran decode at 15% of the bandwidth ceiling with the bus about 70% idle. ([sybil-solutions/inference-optimisation-skill#29](https://github.com/sybil-solutions/inference-optimisation-skill/pull/29))
- **[S: Apple Metal] On lower-TFLOP Apple GPUs, a complex k-quant can lose to a uniform 4-bit.** On an M1 Pro (4.78 TFLOP/s), `Groot-19B-A3B` was faster at `Q4_0` (44.7–47.6 tok/s) than `Q2_K` (40.4) or `Q3_K_M` (34.9). ([sybil-solutions/inference-optimisation-skill#35](https://github.com/sybil-solutions/inference-optimisation-skill/pull/35))
- **[G] Kernel thread counts and split-K tuned for one card are wrong for another.**
  - B70: 4096 → 1024 threads took code c1 from 48.5 to 56.9.
  - B390: 256 threads was a small win over defaults copied from a larger card.
- **[S: CUDA, XPU] Under decode graphs, fusing small kernels rarely helps.** Three separate fusion attempts on B390 (fused GEMV, shared-expert fusion, fold attention) were correct and gave 0% gain. The time is inside the big kernels. This is evidence from graph replay, not a Metal lever.
- **[G] KV cache dtype is a trade.**
  - FP8 KV halves memory, but halved attention throughput on one flash-attention kernel (39 vs 69–74 TFLOPS). Dequantizing blocks to fp16 with an LSE merge recovered it: 128K prefill 760 → 1,059 tok/s.
  - On a model with KV in only 16 of 64 layers, q8_0 KV went from 45.4 to 27.0 tok/s on llama.cpp. A later llama.cpp run on the same architecture class (Arete-27B, 16 of 64 KV layers, 2× RTX 3060) saw no meaningful dtype gap across q4_0, mixed q8_0/q4_0, q8_0, and f16. Measure it on the stack you are tuning. ([sybil-solutions/inference-optimisation-skill#16](https://github.com/sybil-solutions/inference-optimisation-skill/pull/16))

## Concurrency and memory

- **[G] For hybrid SSM/GDN/Mamba models, state slots and page size cap concurrency, not KV tokens.**
  - SGLang refused to schedule more than 1 request until `--max-mamba-cache-size` was raised.
  - Keeping vLLM's exact 1,600-token block instead of rounding to 2,048 raised c16 from 10 to 14 streams, +17% aggregate.
- **[G] Size the KV pool to N × context deliberately, and prove it with a concurrent full-length soak.** B390: 264K → 1.05M tokens (4 × 256K); the soak found 4/4 needles at a 36.8 GiB peak.
- **[G] Enable prefix caching explicitly.** A cache that writes a directory, including a hot tier that spills when the tier overflows, takes the disk-budget check in `SKILL.md` section 0. Enable that cache only when the check is clear or the user has accepted the warning. A prefix cache that never writes a directory skips that check. Enable that prefix cache, and confirm a per-phase list (`prefill_<L>_cached_tokens`, `long.cached_tokens`, `c1_cached_tokens`) shows a hit. The top-level `cached_tokens` is the sum of non-negative hits across the run, so a single cold sample does not make the whole row 0. Some engines disable prefix caching silently for hybrid models.
  - 66K-token turn-2 TTFT: 36 s → 0.45 s.
  - 32K-token turn-2 TTFT: 29 s → 0.95 s.
  - **[S: oMLX / Apple Metal]** Persistent SSD prefix caching on an M5 Max `Qwen3.8-Flash-Next` (116K–119K context): warm hot-cache TTFT dropped 44.66 s → 3.15 s (14.2×), and a full cold restart dropped 45.48 s → 5.61 s (8.1×, 114,688 tokens restored across the reboot). A cache that large is part of the system you measured. ([sybil-solutions/inference-optimisation-skill#35](https://github.com/sybil-solutions/inference-optimisation-skill/pull/35))
- **[S: oMLX / Apple Metal] Memory-guard tuning on SSD-offloaded MoEs.** On a 128 GB M5 Max serving 320B `GLM-5.3-Flash` at 128K, switching `--memory-guard` from `balanced` to `aggressive` cleared 2,082 throttle events and lifted prefill 182 → 682 tok/s (3.7×) with 0.0 MiB swap growth. Re-run the needle if the guard or chunked prefill changes. ([sybil-solutions/inference-optimisation-skill#35](https://github.com/sybil-solutions/inference-optimisation-skill/pull/35))
- **[S: llama.cpp / Apple Metal] Keep the Metal build current, and A/B it.** Moving llama.cpp Metal from b12600 to b12843 on an M5 Max lifted `Groot-19B` 130.1 → 143.2 tok/s (+10.1%), `Ornith-35B` 135.1 → 145.9, `Flint-40B` 106.7 → 115.2, and `Nemotron-3.5-Bolt-74B` 19.6 → 55.8 tok/s (+2.85× decode, +3.57× prefill). A build that sits between those two (for example 12774 on an M4 Max) is a hypothesis for an A/B on a GGUF already on disk, not a promised speedup. `--poll 0` is a separate knob that [sybil-solutions/inference-optimisation-skill#35](https://github.com/sybil-solutions/inference-optimisation-skill/pull/35) says to test. It was not part of the measured b12600 → b12843 sweep.
- **[G] Memory outside the framework allocator causes OOMs.** Examples: a library scratchpad, a new primitive per shape, allocator fragmentation. Route scratchpads through the allocator, pad shapes to a few buckets, and use `expandable_segments:True`.
- **[G] Leave headroom.** Over-allocating device memory on Arc livelocked the machine; keep ≥1.5 GB free. vLLM on unified memory checks `gpu_memory_utilization` against free *host* RAM.

## Prefill

- **[G] Chunk size trades prefill throughput against decode stalls for other users.**
  - B70: 8,192 → 2,048 cut the worst stall from 7.1 s to 1.95 s for −4% decode; 4,096 was the compromise.
  - B390: 1,024 → 4,096 combined with INT8 GEMMs was +50% at 32K.
- **[G] Swap in a faster attention library before writing one.**
  - oneDNN fused SDPA: +7–18% over FA2 at 4K–254K.
  - A hand-written flash attention reached only 48 vs 61 TFLOPS.
- **[G] Int8/fp8 prefill GEMMs, a labelled lossy trade.** In a Hadamard-rotated domain, per-row scales suffice. All linears ran 1.89× faster with NLL +0.17% and top-1 agreement 97.2%; decode stayed bit-exact. Prefill is often compute bound, so this pays.
- **[G] Grouped MoE GEMMs: avoid padding cliffs and reuse decoded weights.**
  - Intermediate block sizes for M = 17–48 rows: −5%.
  - A 64-row M-block, which halves weight decode per row: +7% end-to-end prefill on B390, bit-exact.
  - An NT=2 tile fix: +22% at c16 on B70.
- **[G] Profile by stage first.** In one 32K prefill, GEMMs were 40% and already at the int8 ceiling, so further GEMM work was pointless.

## Kernel work (after config levers plateau)

- Write a bit-exact or tight-tolerance test against the old kernel at every row count M you serve.
  - A "−4%" kernel once produced wrong outputs that a two-path test missed.
  - A 4-level lossless check: weights bit-identical → each layer vs fp64 → graph vs eager → model KL.
- Read the ISA. On B70, stride-3 register regions turned into per-element moves; making them planar took the LM head from 4.05 to 1.72 ms.
- Check memory-model fences on new GPU generations. Split-K partial stores on Xe3 needed L1-uncached stores plus a cache-clean fence. Without them, results were silently wrong at some M.
- Measured and rejected on Intel Xe (try with care elsewhere):
  - fused single-kernel linear (serialized tail);
  - software pipelining or prefetch (register spills, M=16 39 → 86 ms);
  - lookup-table codebooks (4× slower than ALU decode);
  - LSC prefetch (noise);
  - async scheduling (0%).

## Qwen4-35B-A3B on Apple Silicon

- **[S: oMLX / mlx-vlm]** Serve with oMLX ≥ 0.8.5. Homebrew 0.8.4 cannot load `qwen4_moe`. mlx-vlm ≥ 0.8.3 can load BF16 with the floating-point n-gram mmap and is a correctness check, not the serve plan: its server defaults to port 8080, `--mtp` does not split this `qwen4_moe` head on 0.8.3, and it does not load oQ or mlx-lm community packs. mlx-lm 0.31.3 does not load the model.
- **[S: oMLX]** Floating-point BF16 mapped rows keep the 20B n-gram table off active MLX memory (~70.97 GB mapped vs ~111.93 GB eager, mlx-vlm #2901, MLX 0.32.5). Quantized and transformed FP8 tables stay eager and resident on mlx-vlm 0.8.3. Faulted mmap pages still occupy unified memory. `--no-mtp` frees a drafter, not that table. Isolate `--paged-ssd-cache-dir`; a shared dir already holds other models' GDN sidecars. `a8_prefill_enabled` is an M5+ numerics change and is not an M4 speedup. Fused GDN decode is already on.
- **[S: oMLX]** Lightning MTP (`mtp_enabled`, `mtp_fixed_depth` capped at 8) is mutually exclusive with DFlash. Qwen4 has no DSpark head. Unaligned continuous batches fall back to MTP off. Sweep depth at concurrency 1; turn MTP off for concurrency until the log shows aligned verify is faster. Native kernels need `make kernels` (the DMG ships them; a pip or Homebrew install may not). The bench ledger names that setting and does not GET or PUT it. `mtp_mode` stays `unknown`. On the server, unset `mtp_fixed_depth` is adaptive (`gotchas.md`).
- **[S: Qwen card]** Thinking sampler is T=1.0, top_p 0.95, top_k 20, min_p 0, presence 0, repetition 1.0, `reasoning_effort` high. Non-thinking is T=0.7, top_p 0.8, top_k 20, min_p 0, presence 1.5, repetition 1.0, `reasoning_effort` off (`enable_thinking` false). `preserve_thinking` defaults on. `examples/config-qwen4-omlx.json` is the non-thinking arm. `examples/config-qwen4-mlx-vlm.json` is the thinking correctness check. On Qwen4 the string `off` turns thinking off; numeric `0.0` can still think. Inkling `none`, `off`, and `0.0` still think. `examples/config-inkling-unbound.json` uses `0.9`.
- **[S: quant]** oQ6e of the uncensored revision is the quality default and oQ4e the speed arm, with the n-gram resident until a measured KV says otherwise. 4-bit of the edited routed experts may weaken the ablation. Do not apply the rank-2 LoRA onto an already-quantized stock pack. The 0.8.5 dashboard oQ path ignores `trust_remote_code` (fixed only after the tag). Eager BF16 does not fit a 90 GiB Metal pool.
