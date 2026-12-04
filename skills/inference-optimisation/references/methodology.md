# Measurement methodology

Most "wins" and "regressions" in inference tuning are measurement errors. In every case below, a check like this changed a conclusion.

## Hardware inputs

- **Measure bandwidth with a chain of copies, especially on Metal.** A single ~1 ms 256 MB Metal copy swung 195.8–445.6 GB/s from GPU clock ramp-up and dispatch overhead. Chaining 32 back-to-back copies after warmup dropped the jitter below 1% (524.6 GB/s on an M5 Max, 168.6 GB/s on an M1 Pro, 91.0 GB/s on an M2 Air). ([upstream PR #35](https://github.com/sybil-solutions/inference-optimisation-skill/pull/35))
- **A model that carries a draft or MTP head is not a bandwidth probe.** It decodes several tokens per forward pass. Two 27B Q4_K_M checkpoints on an RTX 3090 hit 91.7 and 71.9 tok/s against a 47.6 tok/s dense ceiling. Check `mtp` / `nextn_predict_layers` before treating a tok/s figure as bytes ÷ bandwidth. ([upstream PR #29](https://github.com/sybil-solutions/inference-optimisation-skill/pull/29))
- **A dtype the device cannot execute natively is a dequant cost.** On an RTX 3090 (`sm_86`), a checkpoint that was 61.7% NVFP4 ran decode at 15% of the bandwidth ceiling with the bus about 70% idle, because that card has no FP4 units. Pick a quant the hardware decodes itself.

## Counting

- **Count tokens with the tokenizer or the server's usage stats, not streamed chunks.** With speculative decoding, engines emit several tokens per SSE chunk; counting chunks under-reported MTP decode. Use `stream_options: {include_usage: true}` or `continuous_usage_stats`, or re-tokenize the output.
- **Size prompts with the real tokenizer.** "Random word" documents were ~3.5 tokens per word, not ~1.3–1.9, so nominal "32K/128K" cells were really 58K/232K. `bench.py` sizes the filler from a short probe against the server tokenizer and records `prompt_tokens`. The 1.6 tokens/word figure is only the fallback when that probe fails. A `--long N` run means about N prompt tokens, so N has to leave room for the reply.
- **Build prompts before the clock starts.** Make them unique per run, with a random prefix, so prefix caching cannot hit, unless you are measuring cache hits deliberately.
- **Decode tok/s:** completion tokens after the first token ÷ time since the first token.
- **Prefill tok/s:** prompt tokens ÷ TTFT on a cold, unique prompt. Report cold and warm (cache-hit) separately; never publish a cache-hit prefill as prefill. The ledger field `cached_tokens` comes from server usage (`prompt_tokens_details.cached_tokens` when the server sends that object). A cold unique prompt should record 0. A prefix-cache result is a cache result when `cached_tokens` is greater than 0.
- **Concurrent throughput (cN):** total completion tokens across N streams ÷ wall time from first start to last finish. Per-stream sums overstate it when streams don't overlap. Verify the server actually ran N at once (`max_running`, state slots).

## Noise

- Expect ±5–10% run-to-run. Sources include:
  - thermals and clocks;
  - power source (a laptop on battery or a balanced profile ran 8–10% slower);
  - background CPU load (a laptop RTX 4080 went 107 → 75 tok/s under light CPU load);
  - prompt content, because acceptance depends on text type.
- Take ≥6 decode samples and use the median. Use a fixed, seeded prompt panel; random prompts moved acceptance from 2.4 to 3.7 and made c1 comparisons pure noise.
- **Interleave runs:** control, candidate, control. Compare a candidate only with its neighbours. Drift over an hour can exceed the effect you are measuring: the same config measured 53.8 and then 49.5 an hour apart.
- **Measure an A/A noise floor on this host before trusting "beats both neighbours."** With nothing changed, the middle run is fastest about one time in three. On one Mac Studio M4 Max afternoon (llama.cpp b8980, a 3.8B Q4_K_M), 15 of 43 unchanged runs beat both neighbours, and none of them beat the better neighbour by more than 2%. That 2% is one model on one afternoon. Run the control back to back on the machine you are tuning, including whatever else is resident, and require the candidate to clear that floor. ([upstream PR #11](https://github.com/sybil-solutions/inference-optimisation-skill/pull/11))
- **When comparing engines,** run them on the same card on the same day, back to back. Accept "B is faster" only if a bootstrap 95% CI of median(B)/median(A) is above 1.0.
- Discard cold first runs and the first boot after a JIT cache miss (36 vs 90 tok/s on one vLLM boot).
- Microbenchmarks need interleaved min-of-N timing; clock ramp-up made one kernel look 2.5× slower than it was.

## Speculative decoding specifics

- Judge per-step time (ms per verify step) and accepted length separately. tok/s = a ÷ step_time.
- Higher acceptance can be slower: a 7-token draft accepted 3.26 vs MTP's 2.85, yet ran 11–14% slower.
- Acceptance counters may only update on request completion, so a short window sees a biased sample. Probe whole requests.
- Acceptance depends on content and temperature. Code and greedy decoding draft far better than sampled prose. Report the panel, temperature and thinking mode with every number.
- **Sweep draft depth per workload.** On Arete-27B / 2× RTX 3060 / llama.cpp, copy-from-context edits gained at 4–5 drafts (5 drafts was +15% at 3K and +22% at 100K versus 3 drafts) while replayed agent turns sat near 3 drafts (4 drafts +2.6%, 95% CI −3.8% to +9.6%; 5 drafts −1.9%). Those counts belong to that box. On this machine, sweep fresh prose, code or copy-from-context, and replayed turns separately. ([upstream PR #19](https://github.com/sybil-solutions/inference-optimisation-skill/pull/19))
- A greedy equivalence check (spec on vs off) can diverge because of numerics: different kernels for M=1 vs M=k rows. Compare logits at the divergence point before calling it a bug. A top-2 tie of 0.016 nats is not a bug.

## Long context

- A fixed decode window can end inside a long prefill. Use a dedicated long-context run: a cold request, then a warm same-document request.
- Retrieval needles (3 random codes at different depths, answered exactly) prove the whole context works. Speed alone doesn't.

## Output sanity

- Flag looping output (repeated shingles), failed requests, an idle GPU (<60% busy in the window), prefill inside the decode window, and KV-bound admission. A 117 tok/s "record" was a model emitting a numbered list in a loop.
- **A decode window under 50 ms is unmeasurable.** oMLX 0.8.2 on an M1 Max returned 64 `!` characters in one streamed chunk and `bench.py` recorded 863,388 tok/s; the honest arms on that box were about 20 tok/s. Word n-grams miss a character flood. The harness marks a sub-50 ms window `COALESCED`, a tiny alphabet `DEGENERATE`, and decode above `max_plausible_tps` (default 2000) `IMPLAUSIBLE`, and drops those samples from the median. ([upstream PR #9](https://github.com/sybil-solutions/inference-optimisation-skill/pull/9))

## Memory

- On unified memory (Apple, Intel/AMD iGPU, GB10/Spark-class), GPU allocations bypass cgroup accounting. A MemAvailable delta showed 14 GiB where the real footprint was 29.4 GiB.
- Sum driver residency (Linux DRM: `drm-resident-*` in `/proc/<pid>/fdinfo`, deduplicated by `drm-client-id`) plus cgroup `anon`. Parse each DRM size in the unit the kernel printed (B, KiB, or MiB). Assuming KiB undercounts a MiB-aligned allocation 1024×.
- On macOS there are no cgroups. `mem.sh` sums `ioreg -r -c IOAccelerator` `"In use system memory"` and the server process-tree RSS. Record `sysctl -n iogpu.wired_limit_mb` (0 means the OS default, not "unlimited") and `vm_stat` / `sysctl -n vm.swapusage` swap beside the sample. Budget the Metal pool the engine reports. The ~75% / ~96 GiB rule of thumb for a 128 GB Mac is that OS default; one 128 GB M4 Max reported a 90 GiB pool (92,160 MiB) via `llama-cli --list-devices`. ([upstream PR #35](https://github.com/sybil-solutions/inference-optimisation-skill/pull/35), [PR #14](https://github.com/sybil-solutions/inference-optimisation-skill/pull/14))
- A VM or container runtime with a large memory reservation is part of the footprint even when it serves no model. Write it into the inventory before treating the host as idle.
- Track the peak with a ~1–5 s sampler, and kill the run at the cap.
- **Wait for the allocator to release the previous model**, not only for the port or `/api/ps` to report it unloaded. A load that starts in that gap fails like a capacity wall. ([upstream PR #29](https://github.com/sybil-solutions/inference-optimisation-skill/pull/29))

## Profiling

- Profile with graphs off to get a per-kernel breakdown, but remember that graphs change launch overhead. Time the graph replay itself for the real step time.
- Profile prefill by stage (GEMM, attention, MoE, linear attention, norms/Hadamards) before picking the next lever.
- Debug builds that remove work (e.g. skipping dequantization) change code generation, so they are not valid lower bounds.
- Read the ISA or assembly when a kernel is "at the limit". Register-region moves, spills and serialized tails hide there.
- **A wall clock near the ceiling does not confirm the ceiling.** See `ceilings.md`: a matching `bytes / bandwidth` on an RTX 3090 still showed the bus mostly idle. Prefer DRAM byte counters.
