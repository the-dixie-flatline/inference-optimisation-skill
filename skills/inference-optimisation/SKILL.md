---
name: inference-optimisation
description: >
  Hill-climb the serving speed of a local LLM on any hardware (NVIDIA, AMD, Intel,
  Apple, unified-memory laptops, multi-GPU) and any quantization (GGUF, EXL2/EXL3,
  AWQ/GPTQ, FP8, MLX, BF16): single-user and concurrent decode tok/s, speculative
  decoding, prefill tok/s, KV cache size, startup time and TTFT, under a memory cap
  and with full-context stability. Computes the theoretical ceiling first, runs
  noise-controlled A/B experiments, keeps a ledger, and qualifies the winner before
  publishing it. Use when asked to optimise, tune, speed up, benchmark or hill-climb
  a model server (vLLM, SGLang, llama.cpp, ExLlama/TabbyAPI, MLX, OMLX, TensorRT-LLM...),
  to find the maximum possible tok/s on a machine, or to publish a tuned recipe.
  Triggers: hill climb, tok/s, decode speed, prefill speed, MTP, EAGLE, draft model,
  speculative decoding, KV cache, disk cache, TTFT, startup time, theoretical maximum.
---

# Inference optimisation (hill-climbing a model server)

You improve how fast a model server runs on one machine, with evidence.
The loop is:

1. Measure the baseline.
2. Calculate the ceiling.
3. Change one thing.
4. Measure it against controls.
5. Keep it or reject it, and write down why.
6. Repeat until the remaining gap needs work out of scope, then qualify and publish.

Detailed references, read when needed:

- `references/ceilings.md`: how to compute theoretical maxima. It includes a worked example.
- `references/methodology.md`: measurement pitfalls and statistics.
- `references/levers.md`: levers by area, ordered by typical payoff, with measured evidence.
- `references/gotchas.md`: engine- and hardware-specific traps.
- `references/publishing.md`: qualification gates, pinning, poster and report.
- `scripts/`: an engine-agnostic harness. It has a bench, ceiling calculator, memory watchdog, serialized queue and ledger. Wave 1 landed through `b82a0f0a7d88c799b11308d26706270b6b622d12`. The lock check and the cap-breach docstring are the cleanup after that parent. `queue.sh` re-reads an empty `ps` line. A second empty line takes the lock when `/proc/<pid>/cmdline` cannot be read. On Linux that file keeps the holder live only when it contains `queue.sh`; a readable empty cmdline does not. The harness pull requests are [the-dixie-flatline/inference-optimisation-skill#1](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/1) (`ceiling.py`), [the-dixie-flatline/inference-optimisation-skill#2](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/2) (`bench.py`), [the-dixie-flatline/inference-optimisation-skill#3](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/3) (`queue.sh`), [the-dixie-flatline/inference-optimisation-skill#4](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/4) (`mem.sh`), and [the-dixie-flatline/inference-optimisation-skill#5](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/5) (these docs). Upstream items are `sybil-solutions/inference-optimisation-skill#N`.

## 0. Before touching anything

- **Write down the targets and constraints** the user gave. Ask only if one is missing and it changes what you do.
  - Metrics that matter: c1 decode, cN decode, prefill at several lengths, TTFT, startup.
  - Memory cap.
  - Context length that must stay stable.
  - Which quality changes are allowed: lossless only, or labelled lossy trades such as int8 prefill.
  - Disk budget, when a cache will spill to disk.
- **Treat disk cache as its own budget.** The RAM cap does not cover it. Run the disk-budget check when a cache writes a directory, before the first enable and before an unattended run while that cache is on. The check does not enable the cache.
  - Read the running engine's version and the cache knobs that version exposes, and decide from those knobs. Do not reuse knobs you remember. See `references/gotchas.md` for engine-specific isolation.
  - Usable free space is free space that is neither purgeable nor held by snapshots.
  - Before any probe, set a directory byte cap inside usable free space that still leaves room for the OS, the log, and the ledger. That directory byte cap is what bounds the probe. The per-token product, a one-stream estimate, and the hot-tier size are not a bound. The RAM cap is not a directory cap. If you cannot set the directory byte cap, do not run a probe. The check is not clear.
  - Disk bytes start when the tier overflows. A full tier has not overflowed, so a probe that only fills the tier writes about 0 bytes per token and did not spill. A probe that does not grow the directory is not a spill probe and is not a clear check. The next check probes again, still under the directory byte cap.
  - Record the directory size, run the probe, turn the writer off, then record the directory size again. If you cannot turn the writer off, the check is not clear. The probe is not the working set. The fixed per-stream cost is the directory growth from the first size to the second, with the writer off, minus the per-token product for that probe's spilled tokens. If you cannot measure those spilled tokens, or that cost is below zero, the check is not clear. The per-token product leaves that fixed per-stream cost out. A size taken before that growth, or while the writer is on, is not the size to compare. A later check uses a size recorded after growth with the writer off, and skips another probe only when that growth is already on disk.
  - Estimate new bytes as measured bytes per token × context × every distinct prompt you will retain. Counting a shared span once is enough; counting it again is safe. Measure that slope at the length you care about. Block overhead on a short context overstates the slope. A tier that stays in RAM hides the slope until the tier overflows, including at the length you care about.
  - The working set is the directory size after the writer is off, plus new bytes that are not already in the directory, plus that fixed per-stream cost for each further prompt the probe did not hold, plus further growth other models will write during the same run when they share the directory. Their present bytes are already in the directory size. If you cannot tell which new bytes are already in the directory, add all of the new bytes. If you cannot tell how many prompts the probe left out, the check is not clear. If you cannot bound the other models' further growth, the check is not clear.
  - The directory byte cap is the only cap in this comparison. If the only cap you can resolve is the RAM cap or the hot tier, the directory has no cap, and the bytes that land are the working set. When the directory byte cap is set, the bytes that land are the smaller of the working set and the directory byte cap. A directory byte cap below the working set costs hits.
  - The check is clear only when a spill probe has grown the directory and the bytes that land fit inside usable free space and usable free space minus the bytes that land still leaves room for the OS, the log, and the ledger. Otherwise warn and wait. Filling the volume sticks the machine.
  - A prefix cache that never writes a directory skips this check. A zero-growth probe does not prove that. A cache that writes a directory, including a hot tier that can overflow, takes this check.
- **Inventory the machine:**
  - accelerator, memory type and size, and whether memory is unified;
  - driver, engine version, model, quantization, current launch command;
  - other residents that hold a memory reservation (a VM or a container runtime counts even when it serves no model).
- **On Apple Silicon, write down the Metal pool the engine reports** (llama.cpp: `llama-cli --list-devices`) and `sysctl -n iogpu.wired_limit_mb`. A value of 0 means the macOS default policy, about 67% of RAM at 24 GB and below and about 75% at 32 GB and above (~96 GiB on 128 GB). It is not a 0-byte cap. A tuned value is `value × 1024 × 1024` bytes, so `92160` is 90.00 GiB. One 128 GB M4 Max printed `92160`, and `llama-cli --list-devices` showed `MTL0` at 92160 MiB. Budget that pool. See `references/gotchas.md`.
- **Measure, don't trust spec sheets:**
  - real memory bandwidth (device copy);
  - real matmul throughput (large GEMM);
  - clocks under load.
- **Read any existing experiment log for this machine and model.** Never rerun a rejected experiment without a new reason.
- **Create the working directory:**
  - `PLAN.md`: a timestamped log of every experiment, with numbers, verdict and reason.
  - `THEORY.md`: the ceilings.
  - `ledger.jsonl`: one line per run, from the harness.
  - `configs/`: one JSON per run.
  - `best-config.json`.

## 1. Ceilings first

Compute the theoretical maximum for each metric before optimising (`scripts/ceiling.py`, `references/ceilings.md`):

- **Decode is memory-bandwidth bound.** Count the bytes read per emitted token:
  - dense weights;
  - active experts: top-k ÷ experts × expert bytes;
  - LM head;
  - KV read at the working context.
  - Divide by measured bandwidth.
  - For a looped model, set `layer_visit_multiplier` from the model config. A missing key is 1. JSON null is an error. It scales dense and routed-expert bytes on decode, and the linear and attention terms on prefill. KV stays outside it unless `kv_per_visit` is set. The LM head, draft weights, and recurrent state stay outside it (`state_visit_multiplier` is the state knob). Confirm the visit count before quoting a percent of ceiling. Inkling 2 Mini (`inkling2_loop`) is `(12 + 12 × 3) / 24 = 2`.
  - Speculative decoding divides the step's bytes by the accepted length. Draft weights are added once per step for the whole step, not once per stream. The draft LM head is often the biggest part of that addition.
  - At concurrency N the aggregate ceiling is `bandwidth × accepted_length × N / step_bytes`. `accepted_length` has to satisfy `1 <= accepted_length <= drafts + 1`. Recurrent state defaults to `2 × recurrent_state_gb` per verified token per stream. KV stays per stream. See `references/ceilings.md`.
- **Prefill is compute bound.** FLOPs per token ≈ `layer_visit_multiplier` × (2 × active params, plus attention at about 4 × layers × heads × head_dim × position). `extra_flops_per_token` is not scaled. Divide by ~50% of measured peak for a practical ceiling.
- **TTFT floor:** one forward pass plus tokenize and schedule.
- **Startup floor:** weight read from disk or page cache plus allocation, assuming JIT and graph caches persist.
- **KV:** bytes per token per layer × the layers that actually have KV (hybrid models have few). That gives how many full-length sequences fit under the memory cap.
  - Qwen4-35B-A3B is not a looped model. `hc_count` 4 is gated-residual streams, not `layer_visit_multiplier` (leave that at 1). The 20B PLE n-gram table is a row gather: put it in `ple_gb` and do not add it to `dense_gb` or `experts_gb`. QSA's core KV is a 2048-token budget (`kv_cap_tokens`, or `indexer_budget` when that key is omitted), not the 1M context. The indexer (`indexer_compress_ratio` 4, `indexer_kv_heads` 1, `indexer_head_dim` 128, `indexer_n_heads` 4) is optional and does not change a dense model that omits it. Active decode bytes are the ~3B, not the 35B and not the table. `examples/ceiling-qwen4-35b-a3b.json` is that shape with a placeholder bandwidth; replace the bandwidth with a measured copy before quoting a tok/s.

Report progress as a percentage of the practical ceiling. If the user's target is above the ceiling, say so early, with the arithmetic.

## 2. Ground rules (non-negotiable)

1. **One change per experiment.** Give each its own config file. Derive new configs from the current best.
2. **Control for noise.** Run-to-run noise is typically ±5–10%.
   - Take ≥6 decode samples per run and use the median.
   - Run controls on both sides of each candidate: control, candidate, control.
   - Accept only if the candidate beats both neighbouring controls on its target metric, beats the better neighbour by more than the A/A noise floor, and regresses nothing by more than ~3%.
   - Measure that floor on this host with `python3 scripts/bench.py aa ledger.jsonl --name PREFIX --metric c1_decode`. It needs at least 5 matching rows (10 or more is better). The printed floor is never negative: it is the largest no-change win over the better neighbour, or 0 when none beat that neighbour. A failed row is not paired with the runs on either side.
   - Repeat any single surprising win.
3. **Keep the environment fixed.** Stay on AC power, on a fixed performance profile, with no other GPU jobs.
   - Other residents still count. A VM or container runtime with a memory reservation is part of the host even when it serves no model. Put it in the inventory, and measure the A/A floor with it running.
   - Make the harness refuse to run on battery (`require_ac`) and flag a run whose probe passes the memory cap.
   - Record the state at the end of each run, and void the run if it changed.
   - Restore any profile you changed when you finish, and tell the user.
4. **Run one GPU job at a time.** Serialize them with `scripts/queue.sh`.
   - The lock is always an atomic `mkdir` of the lock directory, with the holder's pid recorded. When `flock` is on `PATH`, the same caller also holds `flock` on the lock file, so a flock caller and a mkdir-only caller exclude each other.
   - A holder is live only when its command contains `queue.sh` and the pid is not this process. `ps` is read once. An empty line is read again, with no sleep between the two reads. A second empty line takes the lock when `/proc/<pid>/cmdline` cannot be read. That is the macOS path: there is no `/proc`, and BSD `ps -p` does not print a blank command for a live process. On Linux that file keeps the holder live only when the text contains `queue.sh`. A readable empty cmdline is not a live holder, so a zombie or a kernel thread does not wedge the waiter. A non-empty command that does not contain `queue.sh` is stale on the first read, and cmdline cannot revive it. A missing or empty pid file is not claimed until it stays that way across 30 × `sleep 0.01` (about 300 ms). The stale directory is claimed with `rename`, not deleted in place, and only while this process holds the sibling reclaim directory (`mkdir` of `<lock>.d.reclaim`). It re-reads the pid after taking that directory. It publishes its own pid into the new lock by renaming a temp file onto `pid`, and only then removes the reclaim directory. A reclaim directory whose pid is dead, or empty past the same 30 × `sleep 0.01` grace, is recovered the same way, so a `SIGKILL` during reclaim does not stick. The directory swap is `rename(2)` that fails when the destination already exists, including an empty directory (`renameat2` with `RENAME_NOREPLACE` on Linux, `renamex_np` with `RENAME_EXCL` on macOS). It does not nest into a leftover directory and it does not replace a new empty one. Each attempt uses a new `<dir>.stale.<pid>.<attempt>` name. On exit, a scratch directory this process created is removed when the pid inside is not a live `queue.sh`. A live `queue.sh` is waited on.
   - Each argument writes `runs-<name>-<utc>-<pid>-<pos>.log`. `queue.sh base cand base` keeps both controls. The queue exits non-zero if any arm fails.
   - Never use `pkill -f`/`pgrep -f` patterns that can match your own shell. On interrupt the queue sends `kill -TERM` to the bench process group.
   - Detach long queues with `nohup bash scripts/queue.sh … > queue.log 2>&1 < /dev/null & disown`. Stock macOS has no `setsid`, and `queue.sh` does not call it.
5. **Enforce the memory cap with a watchdog.** That cap is RAM. It does not limit disk. When `memory.probe` is set, `bench.py` reads the probe's stdout as a byte count. Above `memory.cap_gib` it logs `MEMORY CAP EXCEEDED`, adds `MEM_CAP`, sets `ok` false, and exits non-zero. It runs the config's `stop` command only when that value is a non-empty argv. An absent key or an empty list does not run. It does not signal a server the config does not name.
   - `examples/config-existing-server.json` is an already-running external oMLX server: `memory.probe` is `mem.sh omlx-server auto`, `cap_gib` is set, and there is no `stop`. A `cap_gib` breach flags the run (`MEM_CAP`) and does not stop the server.
   - Add `stop` only when the harness should manage that server. Use an argv list that aborts, drains, then stops with a timeout, as in `examples/config-sglang-docker.json`. The same `stop` runs on a cap breach and before the next `launch`. Leave `stop` out when the server was already running and you did not start it.
   - On unified memory, GPU allocations do not show in cgroup counters or MemAvailable.
   - On Linux, measure driver residency (`drm-resident-*` in `/proc/<pid>/fdinfo`, in the B/KiB/MiB unit the kernel printed, or `nvidia-smi`) plus process anonymous memory.
   - On Darwin, point a per-process cap at `mem.sh omlx-server auto` or `mem.sh inference auto`. `auto` is per-process RSS and does not add Metal. `metal` is system-wide `"In use system memory"`. `unified` is `max(RSS, system Metal)`. Both of those include WindowServer and every other Metal client. Never add RSS and Metal. The ledger stores `mem_peak_gib` from the probe's stdout integer. `inference` also matches `python -m mlx_vlm.server` via the `mlx_vlm` pattern, and that pattern does not match `mlx_lm` or a generic `python`. Mode `telemetry` prints `rss_bytes`, `metal_in_use_bytes`, and `swap_used_bytes` separately. With `memory.telemetry` true on Darwin, the ledger may also store `mem_metal_gib` and `swap_delta_mib`. Those are not added to `mem_peak_gib`. Do not point the watchdog probe at `telemetry` or `--report`. See `references/gotchas.md`.
6. **Stability gates.** A config is only "best" after it passes:
   - a long-context retrieval run, with needles in a ~50% then ~100% document of the longest length whose request finished, found exactly. Try the length you care about. An abort during prefill is a length that did not finish. The advertised window is a separate number.
   - a soak with concurrent full-length requests, if the KV pool is sized for N users;
   - a greedy output equivalence check, if the change claims to be lossless.
7. **Never force-kill a server mid-batch.** Abort requests, wait for the drain, then stop with a timeout. A forced stop mid-prefill has caused GPU driver faults.
8. **Verify outputs, not just speed.** Flag degenerate or looping output, failed requests and an idle GPU. A suspiciously fast result is usually broken output. A reply that stops on the first token has no decode rate. A smoke that returns the expected text shows the server answered. It is not a decode sample.
9. **Log everything in `PLAN.md`,** including failures and why they failed. Negative results are the most reusable output.
10. **Secrets:** never ask twice for a credential the user already saved. Never print it, and never copy it or its path into anything published. When the server requires a bearer token, set `api_key_env` in the bench config to the name of the environment variable that holds it (`--api-key-env` does the same for one run). The harness reads that variable at startup, sends `Authorization: Bearer` on `/v1/models` and on chat requests, and exits if the variable is empty or unusable. The token is not written to the config, the ledger, or the log. The variable name is not written to the ledger either.

## 3. The loop

```
baseline → profile → pick the lever with the largest (ceiling gap × likelihood) → config → A/B with controls
   ↑                                                                                         ↓
   └──────── update best-config + PLAN.md + ledger ←──── accept / reject with reason ←───────┘
```

### Lever order

Cheapest first; see `references/levers.md` for evidence.

1. **On a new machine, bake off the engines already installed** before tuning flags. On the Macs in [sybil-solutions/inference-optimisation-skill#7](https://github.com/sybil-solutions/inference-optimisation-skill/pull/7) and [sybil-solutions/inference-optimisation-skill#23](https://github.com/sybil-solutions/inference-optimisation-skill/pull/23), the engine moved Inkling more than the later config levers. Read the startup log after every engine bump.
2. **Persistent JIT, compile and graph caches** (startup −50–70%). Also use eager safetensors loading instead of mmap where it is slow.
3. **Decode graph capture, on CUDA and XPU backends:** often 2× c1 on their own. Apple Silicon / Metal has no CUDA graph and no XPU graph to capture. On those runs the early levers are the engine, a ceiling that includes loop visits, and the measured Metal pool.
4. **Speculative decoding:**
   - Choose the method (built-in MTP, EAGLE, a draft model, or a llama.cpp-style n-gram drafter). Qwen4's n-gram table is a per-layer embedding, not that drafter, and DSpark is a different speculative head Qwen4 does not have. Qwen4's 2B head is Lightning MTP. Sweep `mtp_fixed_depth` at concurrency 1 and turn MTP off for unaligned batches until a log shows aligned verify is faster. Ledger `omlx_knob` is the oMLX setting name `mtp_fixed_depth` (`omlx_knob_kind` `setting-name`). Config `mtp_depth` stays under `mtp_depth` with `depth_source` `config`. The ledger does not copy that integer into `mtp_fixed_depth`. `mtp_mode` is `unknown` because the harness does not GET admin settings: omitted depth is not recorded as adaptive, and a configured depth is not recorded as fixed. On the server, null `mtp_fixed_depth` is adaptive and an integer is fixed drafts. The harness does not PUT that setting. Record `mtp_accepted_length` only from a field of that name. Keep OpenAI `accepted_prediction_tokens` in its own field: it is a completion total, not tokens per step.
   - Sweep draft depth separately for fresh prose, copy-from-context or code edits, and replayed agent turns. One depth does not win all three. Also sweep per concurrency and context. [sybil-solutions/inference-optimisation-skill#19](https://github.com/sybil-solutions/inference-optimisation-skill/pull/19) is the statement of why; the draft counts in that pull request belong to its 2× RTX 3060 box.
   - Prune the draft LM head's vocabulary.
   - Keep sampling on the GPU.
   - Make sure verify runs with decode-style attention.
5. **Concurrency and KV sizing:**
   - Set max running requests and the KV pool to N × context.
   - For hybrid SSM/GDN models, size the state slots. They, not KV, often cap concurrency.
   - A cache that writes a directory, including a hot tier that spills when the tier overflows, takes the disk-budget check in section 0. Enable that cache only when the disk-budget check is clear or the user has accepted the warning. A prefix cache that never writes a directory skips the disk-budget check. Enable that prefix cache. On either path, read the per-phase lists: `c1_cached_tokens`, `c<N>_cached_tokens`, `prefill_<L>_cached_tokens`, and `long.cached_tokens`. The top-level `cached_tokens` is the sum of non-negative hits across the whole run, or absent when every sample omitted the field. A missing field is not stored as 0. Nested `prompt_tokens_details` wins when it has a non-negative count among `cached_tokens`, `cache_read_input_tokens`, and `prompt_cache_hit_tokens`; otherwise the same names at the top level count. Measure the fixed prefix once, as the token count of the same request with an empty user turn. If that request is rejected, use the longest shared prefix of at least two cold prompts, stopping before the user text. A cold unique body shows 0, that prefix length, or an omitted field, on that phase. A hit longer than the prefix means some of the body was cached. Any other positive hit is not a clean cold prefill. A prefix-cache result is a cache result when the hit covers the body you meant to cache. `cached_token_rate` is cached tokens divided by prompt tokens where both exist.
6. **Prefill:**
   - Tune chunk size; it trades throughput against decode stalls.
   - Use a faster attention library.
   - Use int8/fp8 prefill GEMMs as a labelled quality trade.
   - Avoid padding cliffs in grouped MoE GEMMs.
7. **Kernel thread and tile sizes:** defaults are often tuned for a bigger card.
8. **Kernel work:** profile, read the ISA, fix the dominant kernel. Do this only after config levers plateau.

### When a lever fails

- **If kernel-count reductions (fusion) give nothing** under CUDA or XPU graphs, the time is inside the main kernels. Stop fusing. Metal runs have no graph capture to hide launch overhead in.
- **If higher acceptance doesn't give higher tok/s,** the draft costs too much. Measure per-step time.
- **If a weird result appears,** suspect the measurement first: tokens counted per streamed chunk, prompt length not measured with the real tokenizer, cache hits, thermal state, or the battery.

### Plateau

Declare a plateau when three consecutive levers land inside noise. Write a STATUS section in `PLAN.md` with:

- best numbers vs baseline vs ceiling;
- what limits further gains, with evidence;
- a ranked list of the remaining levers and their estimated cost.

Then keep the loop alive at a slower cadence if the user said "don't stop", or hand back.

## 4. Qualify and publish

See `references/publishing.md`.

- Pin weights by revision, engine by image digest or source commit, and kernels by commit. Build the published artifact from those pins in a clean checkout, never from a dirty tree.
- Run the acceptance gates on the clean build: load, chat, reasoning, tools round-trip, a long-context needle, and speed.
- Then A/B the clean build against your best image to prove they match.
- Report which numbers come from which harness. Gate numbers (e.g. thinking on, first 30 s) and hill-climb numbers (thinking off, medians) are not comparable.

## 5. Reporting to the user

- **Start with a table:** metric, baseline, now, ceiling, how it was measured (median of N, cold or warm, which harness).
- **Then:** what got the gains, why it stops here, the known limitations, and the system state you changed (power profile, running servers, uncommitted code, branches that must not be deleted).
- **Say plainly** what was not verified.
- **When asked to free the GPU:** drain, stop the server, confirm no processes and an idle clock, and end any loop.
