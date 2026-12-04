# inference-optimisation

An agent skill for **hill-climbing the speed of a local LLM server** on any hardware and any quantization. It covers:

- single-user and concurrent decode
- speculative decoding
- prefill
- KV cache size
- startup time and time to first token

It works under a memory cap, and every result has to survive a full-context stability check.

## Fork and attribution

This repository is an actively maintained fork of [sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill).

The original skill was written by [0xSero](https://github.com/0xSero) and the Sybil Solutions contributors, and released under the MIT License (copyright 2026 Sybil Solutions contributors). `LICENSE` in this tree is that notice, unchanged. Forking and adapting the skill is allowed under that license, and this copy keeps the notice with it.

Upstream `main` is the single commit `fda968e` (17 Nov 2026). The open community queue on that repository had not been merged as of 4 Dec 2026. This fork takes the measurement procedure from that snapshot and lands the fixes that make it usable on Apple Silicon, macOS, and OMLX, along with the other open fixes that belong on any machine. [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) records each upstream issue and pull request, who opened it, and whether this fork has landed it, landed part of it, or left it.

Wave 1 landed through `b82a0f0a7d88c799b11308d26706270b6b622d12`. Those five pull requests are the harness this tree started from. `bench.py` is that harness plus the cap-breach docstring, and `queue.sh` has the liveness check described with the script below. Upstream item numbers are written `sybil-solutions/inference-optimisation-skill#N` so they are not read as this fork's pull requests.

- [the-dixie-flatline/inference-optimisation-skill#1](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/1), `ceiling.py` (merge `672095f4b497b601e631c576556a6f306a6665e4`, harness `5ea66653dc46dd8e0bfa8654b0d234dec8c2b051`)
- [the-dixie-flatline/inference-optimisation-skill#2](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/2), `bench.py` (merge `b82a0f0a7d88c799b11308d26706270b6b622d12`, harness `708e45e98599c26648edaeebc54c1eb78bfdb821`)
- [the-dixie-flatline/inference-optimisation-skill#3](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/3), `queue.sh` (merge `b90a33e686351177792d73d1116b1cf8e22643c2`, harness `e158403d7f1eb38867466094ee53026b29961592`)
- [the-dixie-flatline/inference-optimisation-skill#4](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/4), `mem.sh` (merge `4e80da7cbff0319e6ddbf1f40563d9a6f7c2a907`, harness `e4fa776a7be3a0638388bb99d332a4e1f9713ac8`)
- [the-dixie-flatline/inference-optimisation-skill#5](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/5), docs (merge `c72d58c48157f01faeacedca17e3bf9a509e4647`, harness `802b9e1486ad969f5ace2f26ed6e707d4fe0a6f1`)

Any agent or CLI that can read Markdown can run the procedure. Point it at [`skills/inference-optimisation/SKILL.md`](skills/inference-optimisation/SKILL.md), or paste [`PROMPT.md`](PROMPT.md) as the task. No particular model or editor is required.

It encodes how the original hill-climbs actually got their speedups. It is a measurement procedure. The workflow:

1. Compute the theoretical ceiling.
2. Change one thing at a time.
3. Measure against interleaved controls.
4. Log every result, including the failures.
5. Gate on long-context retrieval.
6. Qualify a clean, pinned build before publishing.

## What we've been able to accomplish

Results from the hill-climbs this skill was distilled from. Every number was measured on the hardware named; see the linked sources for methods and raw data.

| Hardware | Model / quant / engine | Before → after |
|---|---|---|
| **Intel Arc B390 iGPU** (laptop, 64 GB unified LPDDR5X, ~115 GB/s) | Ornith-1.5-35B-A3B, EXL3 4 bpw, SGLang XPU + MTP | Decode, 1 user: 43.6 → **53 tok/s** (median)<br>Decode, 4 users: 84.7 → **103 tok/s**<br>Prefill 32K: 1,037 → **1,660 tok/s**<br>Prefill 256K: 297 → **628 tok/s** (2.1×)<br>KV cache: 264K tokens → **4 × 256K**<br>Startup: 113 → **43 s**<br>Registry Lab gates: decode 28.6 → **41.0**, prefill 255 → **667** |
| **Intel Arc Pro B70** | Qwen3.8-27B, EXL3 4 bpw, vLLM + custom XPU kernels | Decode: **91.2 tok/s** at 1 user, **365** at 16 (prose, thinking on)<br>Same card with llama.cpp Q4_K_M: 25.0<br>Prefill 4K/32K/128K/254K: 1,654/1,434/928/650 → **2,421/2,259/1,415/911**<br>Agent-session replay: 193 → **147 s** |
| **Intel Arc Pro B70** | Same model, SGLang + the same kernels | Decode, 1 user: **82.6 tok/s**, vs vLLM 75.7 on the same card and day |
| **RTX 3090** | Qwen3.8-27B EXL3 3 bpw + MTP | **96.2 tok/s** prose / **141.1** code, 1 user |
| **RTX 3090** | Qwen3.6-35B-A3B EXL3 3 bpw + MTP | **251.7 / 357.9 tok/s**, 1 user |
| **RTX 3090** | Flash-Next EXL3, 256K context | MTP: 45.5 → **65.6 tok/s** |
| **4× H200 NVL** | DeepSeek-V4.1-Flash, vLLM + speculative decoding | Crashed under load → **229.1 tok/s** decode, **17,546 tok/s** prefill; all six gates pass |

Sources:

- [local-ai-registry](https://github.com/sybil-solutions/local-ai-registry):
  - [Ornith B390 recipe](https://github.com/sybil-solutions/local-ai-registry/tree/main/data/sources/ornith-b390-exl3), with the full hill-climb log in [PR #453](https://github.com/sybil-solutions/local-ai-registry/pull/453)
  - the RTX 3090 and H200 recipes
- [trellis-serve](https://github.com/sybil-solutions/trellis-serve):
  - `xpu/README.md`, `xpu/docs/PROGRESS.md` and `xpu/docs/SGLANG.md` for B70
  - `cuda/README.md` for the RTX 3090
- [qwen-serve](https://github.com/sybil-solutions/qwen-serve)

### Reading the B390 result

That run is the one this skill grew out of. Its ceiling calculation said:

- **Decode:** 100 tok/s for one user was only reachable with two useful speculative drafts. This model's draft head accepts ~14% at depth 2, so the practical target was ~88–97 tok/s. We reached ~55% of it; the rest is GEMV kernel efficiency.
- **Prefill at 256K:** we reached 628 tok/s against a ~670–684 tok/s ceiling.

The skill makes the agent compute this up front, so it can tell you early when a target is above the physics.

## How it works

```
                ┌────────────────────────────────────────────────────────────────┐
  measure HW ─▶ │ THEORY.md: bytes/token ÷ bandwidth, FLOPs/token ÷ 50% peak, KV │
                └────────────────────────────────────────────────────────────────┘
                                         │
    baseline ─▶ profile ─▶ pick lever (ceiling gap × likelihood) ─▶ configs/NEW.json
                    ▲                                                     │
                    │                                    queue.sh ctl NEW ctl (serialized, AC-only,
                    │                                    memory watchdog, ≥6 samples, medians)
                    │                                                     │
   PLAN.md + ledger.jsonl ◀── accept only if it beats BOTH neighbouring controls ──┘
          │                    and regresses nothing by >3%
          ▼
  long-context needle gate ─▶ concurrent full-KV soak ─▶ plateau? ─▶ pinned clean build
                                                                      ─▶ acceptance gates ─▶ publish
```

The skill has three parts:

**[`SKILL.md`](skills/inference-optimisation/SKILL.md): the procedure.**
- Inventory, ceilings, ground rules, the loop and lever order.
- When to stop, how to qualify and publish, and how to report.

**[`references/`](skills/inference-optimisation/references): loaded only when needed.**
- [`ceilings.md`](skills/inference-optimisation/references/ceilings.md): how to compute decode, prefill, TTFT, startup and KV maxima, with a worked example.
- [`methodology.md`](skills/inference-optimisation/references/methodology.md): measurement traps. Chunk-counted tokens, mis-sized prompts, acceptance counters, drift, unified-memory accounting.
- [`levers.md`](skills/inference-optimisation/references/levers.md): every lever with measured evidence. It is tagged general vs stack-specific.
- [`gotchas.md`](skills/inference-optimisation/references/gotchas.md): known traps in vLLM, SGLang, llama.cpp and ExLlama, and on Intel, NVIDIA, Apple and AMD hardware.
- [`publishing.md`](skills/inference-optimisation/references/publishing.md): pinning, clean builds, the six acceptance gates, proving the build matches the best, results cards.

**[`scripts/`](skills/inference-optimisation/scripts): a small, engine-agnostic harness.** It is standard-library Python plus bash. The contracts below are the harness on `main`.
- `bench.py` ([the-dixie-flatline/inference-optimisation-skill#2](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/2)) benchmarks any OpenAI-compatible server (vLLM, SGLang, llama.cpp, MLX, OMLX, and others). Python 3.9+. It measures:
  - startup and short-prompt TTFT;
  - c1 decode, the median of the accepted `--reps` samples (default 6), with a fixed `max_tokens` of 512;
  - cN aggregate decode from the streams that survive the quality flags (the ledger key still uses the configured N);
  - cold prefill at several lengths (`max_tokens` 1, `temperature` 0.0);
  - long-context needle retrieval (`--long`, `max_tokens` 256, temperature from the config, or 0.0 when that key is absent);
  - peak memory, from the watchdog probe's stdout bytes only (`mem_peak_gib`).

  A run is ok only when every c1 rep is accepted. `LOOP`, `DEGENERATE`, `COALESCED`, and `IMPLAUSIBLE` (default cap 2000 tok/s) are dropped from the median. `COALESCED` means one content-bearing SSE event when `completion_tokens` is greater than 1, including when the usage frame arrives later than 50 ms. Several content events inside a short window stay measurable. `DEGENERATE` is an empty or whitespace body with `completion_tokens` greater than 1, or one character repeated for at least 8 non-space characters. Token counts come from server usage (`prompt_tokens` and `completion_tokens` are required). The ledger field `cached_tokens` is the sum of non-negative cache hits across the run, or omitted when none were reported. `cached_token_rate` is that sum divided by prompt tokens on the samples that reported both. Per-phase lists are `c1_cached_tokens`, `c<N>_cached_tokens`, `prefill_<L>_cached_tokens`, and `long.cached_tokens`. An omitted usage field is left out, not stored as 0. `python3 scripts/bench.py aa ledger.jsonl --name PREFIX --metric c1_decode` prints the A/A noise floor. It needs at least 5 matching rows, and the floor is never negative. When the server requires a bearer token, set `api_key_env` to the name of an environment variable. The value is sent as `Authorization: Bearer` and is not written to the config, the ledger, or the log. The variable name is not written to the ledger either. `examples/config-existing-server.json` sets a probe and `cap_gib` and has no `stop` command. A `cap_gib` breach flags the run (`MEM_CAP`) and does not stop the server. Add `stop` only when the harness should manage the server.
- `ceiling.py` ([the-dixie-flatline/inference-optimisation-skill#1](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/1)) computes the theoretical ceilings from a JSON of measured bandwidth and FLOPs plus component sizes. Aggregate decode is `bandwidth * accept * n / step_bytes`. `accept` has to satisfy `1 <= accept <= drafts + 1`. Draft weights are counted once per step, for the whole step. Recurrent state defaults to `2 * recurrent_state_gb * (drafts + 1)` per stream. `layer_visit_multiplier` (default 1 when the key is absent; JSON null is an error) scales dense and routed-expert bytes on decode and the linear and attention terms on prefill. Inkling 2 Mini is `(12 + 12 * 3) / 24 = 2`. On `examples/ceiling-ornith-b390.json` that script prints c1 at 4K of 68 / 88 / 102 and c4 at 4K of 142 / 159 / 174. Upstream `fda968e` printed 567 / 607 / 648 for those c4 cells.
- `queue.sh` ([the-dixie-flatline/inference-optimisation-skill#3](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/3)) is a serialized, detachable run queue. It always takes an atomic `mkdir` lock. When `flock` is on `PATH` it also holds `flock`, so the two kinds of caller exclude each other. A holder is live only when `ps` shows that pid is still `queue.sh`. An empty `ps` line is read again, with no sleep between the two reads. A second empty line takes the lock when `/proc/<pid>/cmdline` cannot be read (macOS has no `/proc`). On Linux that file keeps the holder live only when it contains `queue.sh`. A readable empty cmdline is not a live holder. A missing or empty pid file is not claimed until that stays true across 30 × `sleep 0.01`, so the open-before-write gap is not a second bench. A recycled pid of another command is stale on the first `ps` read and is claimed with `rename`, so it does not wedge the queue. That rename runs only while the waiter holds `<lock>.d.reclaim`. It re-reads the pid after the `mkdir`, publishes its own pid before releasing the reclaim directory, and recovers a dead reclaimer's directory the same way. The swap is `rename(2)` that fails if the destination exists, including an empty directory, so a leftover `<dir>.stale.<pid>` directory cannot be nested into. Each attempt uses a new `<dir>.stale.<pid>.<attempt>` name, and exit removes a scratch directory that does not hold a live `queue.sh`. Each arm writes `runs-<name>-<utc>-<pid>-<pos>.log`, so `queue.sh base cand base` keeps both controls. The queue exits non-zero if any arm fails. Detach with `nohup bash scripts/queue.sh … > queue.log 2>&1 < /dev/null & disown`. The script does not call `setsid`.
- `mem.sh` ([the-dixie-flatline/inference-optimisation-skill#4](https://github.com/the-dixie-flatline/inference-optimisation-skill/pull/4)) is `mem.sh [--report] TARGET [auto|unified|metal]`. On Darwin, `auto` prints per-process RSS and does not add Metal. `metal`, and the target word `metal`, print system-wide `"In use system memory"`. `unified` prints `max(RSS, system Metal)`. Both of those include WindowServer and every other Metal client, so they are the wrong figure for a per-process cap. Never add RSS and Metal. The ioreg read is `ioreg -r -d 1 -c IOAccelerator`. Each of `"In use system memory"=<digits>` and `"Alloc system memory"=<digits>` keeps its own maximum, and Alloc is used only when In-use is absent. The IOReport channel id `6442450945` is not a byte count. `iogpu.wired_limit_mb=0` is the macOS default policy. A tuned value such as `92160` prints as 90.00 GiB. `vm.swapusage` is current swap. `vm_stat` pageouts and swapouts are cumulative since boot. Those lines are on stderr, or on stdout with `--report`. The watchdog stores only the one integer on stdout, so do not pass `--report` as the probe. Target `inference` matches the basename `omlx-server`. A raw substring `srv` matches none of the server basenames, and a miss in `auto` prints `error` and exits non-zero. On Linux, `auto` still sums driver residency and anonymous memory. `mem.sh --to-bytes N [unit]` converts B, KiB, MiB, and GiB. cgroup counters miss unified-memory GPUs.

## Install

Clone this fork. Any agent or shell on the machine that serves the model can follow it. Copy `skills/inference-optimisation` into whatever skill directory that agent reads, point the agent at `skills/inference-optimisation/SKILL.md`, or paste [`PROMPT.md`](PROMPT.md) as the task.

```bash
git clone https://github.com/the-dixie-flatline/inference-optimisation-skill
```

Then ask, for example:

- "hill-climb decode and prefill for the model on :8090 under the measured Metal pool"
- "what's the theoretical max tok/s for this model on this machine?"

## Quick start without an agent

```bash
S=skills/inference-optimisation
python3 $S/scripts/ceiling.py $S/examples/ceiling-ornith-b390.json        # ceilings
mkdir -p configs && cp $S/examples/config-existing-server.json configs/base.json   # from the repo root: oMLX on 127.0.0.1:8090, probe mem.sh omlx-server auto; edit model and cap_gib; OMLX_API_KEY is the env-var name, not the token
python3 $S/scripts/bench.py run configs/base.json --long 131072            # one run
bash $S/scripts/queue.sh base cand base                                     # interleaved A/B
python3 $S/scripts/bench.py show                                            # ledger table
```

`examples/config-existing-server.json` is an already-running oMLX server. It sets a memory probe and `cap_gib` and has no `stop` command. A `cap_gib` breach flags the run (`MEM_CAP`) and does not stop the server. Add a `stop` command to the copy under `configs/` only when the harness should manage the server. The abort-then-drain shape is `examples/config-sglang-docker.json`.

## Principles that carried the most weight

- **Ceilings first.** If you don't know the maximum, you can't tell whether 53 tok/s is great or bad, or whether "100 tok/s" is possible.
- **Noise is ±5–10%.** Most single-run "wins" are drift. Interleave controls and use medians.
- **Measure what matters:**
  - real tokens, not stream chunks;
  - real prompt lengths, from the tokenizer;
  - real memory, including GPU residency on unified memory.
- **Speculative decoding is about per-step cost, not acceptance.**
  - Prune the draft head's vocabulary.
  - Sweep draft length per workload (fresh prose, copy-from-context, replayed agent turns), and again per concurrency and context.
  - Keep sampling on the device that runs the model.
- **Budget the memory the machine actually wires.** On Apple Silicon, write down the Metal pool the engine reports. `iogpu.wired_limit_mb` of 0 is the macOS default policy (about 75% of RAM at 32 GB and above, ~96 GiB on 128 GB), not a measured 0-byte cap. A tuned Mac that prints `92160` is reporting 90.00 GiB. One 128 GB M4 Max printed `92160`, and `llama-cli --list-devices` showed `MTL0` at 92160 MiB. Do not add process RSS to system Metal: on that Mac an idle oMLX RSS near 18.5 GiB sat beside about 2 GiB of `"In use system memory"`, and a short chat moved the system counter to about 21 GiB while RSS barely moved.
- **Prove full-context stability** with exact-match needles and a concurrent full-KV soak before calling anything "best".
- **Write down failures.** Most of the value in `PLAN.md` is the list of things that did *not* work and why.

## Contributing

PRs with new levers, gotchas or results are welcome. Each needs the hardware, model, quantization, engine version, before → after numbers, how they were measured, and a link to raw data.

## License

MIT
