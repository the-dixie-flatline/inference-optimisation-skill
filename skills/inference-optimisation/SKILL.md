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
  speculative decoding, KV cache, TTFT, startup time, theoretical maximum.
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
- `scripts/`: an engine-agnostic harness. It has a bench, ceiling calculator, memory watchdog, serialized queue and ledger.

## 0. Before touching anything

- **Write down the targets and constraints** the user gave. Ask only if one is missing and it changes what you do.
  - Metrics that matter: c1 decode, cN decode, prefill at several lengths, TTFT, startup.
  - Memory cap.
  - Context length that must stay stable.
  - Which quality changes are allowed: lossless only, or labelled lossy trades such as int8 prefill.
- **Inventory the machine:**
  - accelerator, memory type and size, and whether memory is unified;
  - driver, engine version, model, quantization, current launch command;
  - other residents that hold a memory reservation (a VM or a container runtime counts even when it serves no model).
- **On Apple Silicon, write down the Metal pool the engine reports** (llama.cpp: `llama-cli --list-devices`) and `sysctl -n iogpu.wired_limit_mb`. A value of 0 means the OS default, which is about 67% of RAM at 24 GB and below and about 75% at 32 GB and above (~96 GiB on 128 GB). Budget the reported pool. One 128 GB M4 Max reported `MTL0` at 90 GiB (92,160 MiB). See `references/gotchas.md`.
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
  - For a looped model, set `layer_visit_multiplier` (default 1) from the model config and scale the dense and expert bytes by it. KV, the LM head, and draft weights stay outside that multiplier. Confirm the visit count before quoting a percent of ceiling. Inkling 2 Mini (`inkling2_loop`) reads those weight bytes about twice.
  - Speculative decoding divides the target's bytes by the accepted length. It also adds the draft's bytes, once per step for every stream, and the draft's LM head is often the biggest part.
  - At concurrency N the aggregate ceiling is `bandwidth × accepted_length × N / step_bytes`. Draft weights are read once per step. KV and recurrent state stay per stream. See `references/ceilings.md`.
- **Prefill is compute bound.** FLOPs per token ≈ 2 × active params, plus attention at about 4 × layers × hidden × position. Divide by ~50% of measured peak for a practical ceiling.
- **TTFT floor:** one forward pass plus tokenize and schedule.
- **Startup floor:** weight read from disk or page cache plus allocation, assuming JIT and graph caches persist.
- **KV:** bytes per token per layer × the layers that actually have KV (hybrid models have few). That gives how many full-length sequences fit under the memory cap.

Report progress as a percentage of the practical ceiling. If the user's target is above the ceiling, say so early, with the arithmetic.

## 2. Ground rules (non-negotiable)

1. **One change per experiment.** Give each its own config file. Derive new configs from the current best.
2. **Control for noise.** Run-to-run noise is typically ±5–10%.
   - Take ≥6 decode samples per run and use the median.
   - Run controls on both sides of each candidate: control, candidate, control.
   - Accept only if the candidate beats both neighbouring controls on its target metric and regresses nothing by more than ~3%.
   - Repeat any single surprising win.
3. **Keep the environment fixed.** Stay on AC power, on a fixed performance profile, with an idle host and no other GPU jobs.
   - Make the harness refuse to run otherwise.
   - Record the state at the end of each run, and void the run if it changed.
   - Restore any profile you changed when you finish, and tell the user.
4. **Run one GPU job at a time.** Serialize them with `scripts/queue.sh`.
   - Where `flock` exists, the lock is `flock`. On macOS, and anywhere `flock` is missing, the lock is an atomic `mkdir` with the holder's pid recorded. A dead pid is taken over so a crashed queue does not wedge the next run. Pid reuse can steal a lock; that is the accepted trade for a local queue.
   - Each argument gets its own log file. `queue.sh base cand base` keeps both controls.
   - Never use `pkill -f`/`pgrep -f` patterns that can match your own shell. On macOS, kill the process group (`kill -- -PGID`) so worker children are not left holding wired memory.
   - Detach long queues with `nohup bash scripts/queue.sh … > queue.log 2>&1 < /dev/null & disown`. `setsid` is absent on stock macOS.
5. **Enforce the memory cap with a watchdog** that kills the run.
   - On unified memory, GPU allocations do not show in cgroup counters or MemAvailable.
   - On Linux, measure driver residency (`drm-resident-*` in `/proc/<pid>/fdinfo`, in the B/KiB/MiB unit the kernel printed, or `nvidia-smi`) plus process anonymous memory.
   - On Darwin, `mem.sh` sums `ioreg -r -c IOAccelerator` `"In use system memory"` and the server process RSS. Record `sysctl -n iogpu.wired_limit_mb` and `vm_stat` swap next to the cap, and compare them with the engine's Metal pool.
6. **Stability gates.** A config is only "best" after it passes:
   - a long-context retrieval run, with needles in a ~50% then ~100% context document, found exactly;
   - a soak with concurrent full-length requests, if the KV pool is sized for N users;
   - a greedy output equivalence check, if the change claims to be lossless.
7. **Never force-kill a server mid-batch.** Abort requests, wait for the drain, then stop with a timeout. A forced stop mid-prefill has caused GPU driver faults.
8. **Verify outputs, not just speed.** Flag degenerate or looping output, failed requests and an idle GPU. A suspiciously fast result is usually broken output.
9. **Log everything in `PLAN.md`,** including failures and why they failed. Negative results are the most reusable output.
10. **Secrets:** never ask twice for a credential the user already saved. Never print it, and never copy it or its path into anything published. When the server requires a bearer token, set `api_key_env` in the bench config to the name of the environment variable that holds it. The harness sends `Authorization: Bearer` on `/v1/models` and on chat requests, and exits if the variable is empty. The config and the ledger store the variable name only.

## 3. The loop

```
baseline → profile → pick the lever with the largest (ceiling gap × likelihood) → config → A/B with controls
   ↑                                                                                         ↓
   └──────── update best-config + PLAN.md + ledger ←──── accept / reject with reason ←───────┘
```

### Lever order

Cheapest first; see `references/levers.md` for evidence.

1. **On a new machine, bake off the engines already installed** before tuning flags. On the Macs in upstream [#7](https://github.com/sybil-solutions/inference-optimisation-skill/pull/7) and [#23](https://github.com/sybil-solutions/inference-optimisation-skill/pull/23), the engine moved Inkling more than the later config levers. Read the startup log after every engine bump.
2. **Persistent JIT, compile and graph caches** (startup −50–70%). Also use eager safetensors loading instead of mmap where it is slow.
3. **Decode graph capture, on CUDA and XPU backends:** often 2× c1 on their own. Apple Silicon / Metal has no CUDA graph and no XPU graph to capture. On those runs the early levers are the engine, a ceiling that includes loop visits, and the measured Metal pool.
4. **Speculative decoding:**
   - Choose the method (built-in MTP, EAGLE, a draft model, n-gram).
   - Sweep draft depth separately for fresh prose, copy-from-context or code edits, and replayed agent turns. One depth does not win all three. Also sweep per concurrency and context. Upstream [#19](https://github.com/sybil-solutions/inference-optimisation-skill/pull/19) is the statement of why; the draft counts in that pull request belong to its 2× RTX 3060 box.
   - Prune the draft LM head's vocabulary.
   - Keep sampling on the GPU.
   - Make sure verify runs with decode-style attention.
5. **Concurrency and KV sizing:**
   - Set max running requests and the KV pool to N × context.
   - For hybrid SSM/GDN models, size the state slots. They, not KV, often cap concurrency.
   - Explicitly enable prefix caching and confirm the ledger field `cached_tokens` is greater than 0. `bench.py` copies it from server usage (`prompt_tokens_details.cached_tokens` when the server sends that object). A cold unique prompt should record 0.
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
