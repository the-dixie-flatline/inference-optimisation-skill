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

Upstream `main` is the single commit `fda968e` (17 Nov 2026). The open community queue on that repository had not been merged. This fork takes the measurement procedure from that snapshot and lands the fixes that make it usable on Apple Silicon, macOS, and OMLX, along with the other open fixes that belong on any machine. [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) records each upstream issue and pull request, who opened it, and whether this fork is landing it now, holding it for a later round, or leaving it.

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

**[`scripts/`](skills/inference-optimisation/scripts): a small, engine-agnostic harness.** It is standard-library Python plus bash.
- `bench.py` benchmarks any OpenAI-compatible server (vLLM, SGLang, llama.cpp, MLX, OMLX, and others). It measures:
  - startup and short-prompt TTFT;
  - c1 decode (median of N) and cN aggregate decode;
  - cold prefill at several lengths;
  - long-context needle retrieval;
  - peak memory, with a cap watchdog.

  It flags looping output, a one-chunk reply whose decode window is under 50 ms, a degenerate character flood, failed requests, and runs on battery. Token counts come from server usage stats, never from streamed chunks. Each ledger row includes `cached_tokens` from that usage object. When the server requires a bearer token, set `api_key_env` to the name of an environment variable; the value stays in the environment and is sent as `Authorization: Bearer`. Everything lands in `ledger.jsonl`.
- `ceiling.py` computes the theoretical ceilings from a JSON of measured bandwidth and FLOPs plus component sizes. Aggregate decode is `bandwidth * accept * n / step_bytes`. Draft weights are counted once per step. KV and recurrent state stay per stream. A looped model sets `layer_visit_multiplier` (default 1) on the dense and expert bytes the loop re-reads.
- `queue.sh` is a serialized, detachable run queue, for interleaving control/candidate/control runs. It locks with `flock` where that command exists, and with an atomic `mkdir` lock (pid recorded, dead pid taken over) on macOS. `queue.sh base cand base` writes a distinct log for each slot, so the first control is kept. Detach with `nohup … & disown`.
- `mem.sh` reports the footprint the watchdog enforces. On Darwin it sums `ioreg -r -c IOAccelerator` `"In use system memory"` and the server process RSS, and the run records `sysctl -n iogpu.wired_limit_mb` plus swap from `vm_stat`. On Linux it sums driver residency (`drm-resident-*` parsed in the unit the kernel printed, or `nvidia-smi`) and anonymous memory. cgroup counters miss unified-memory GPUs.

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
mkdir -p configs && cp $S/examples/config-existing-server.json configs/base.json   # edit base_url/model; set api_key_env when the server requires a bearer token
python3 $S/scripts/bench.py run configs/base.json --long 131072            # one run
bash $S/scripts/queue.sh base cand base                                     # interleaved A/B
python3 $S/scripts/bench.py show                                            # ledger table
```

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
- **Budget the memory the machine actually wires.** On Apple Silicon, write down the Metal pool the engine reports and the `ioreg` residency. A fixed fraction of physical RAM, including the "~75% on machines with at least 32 GB, ~96 GiB on 128 GB" default, is only the OS guess when `iogpu.wired_limit_mb` is 0. One 128 GB M4 Max reported a 90 GiB pool (92,160 MiB).
- **Prove full-context stability** with exact-match needles and a concurrent full-KV soak before calling anything "best".
- **Write down failures.** Most of the value in `PLAN.md` is the list of things that did *not* work and why.

## Contributing

PRs with new levers, gotchas or results are welcome. Each needs the hardware, model, quantization, engine version, before → after numbers, how they were measured, and a link to raw data.

## License

MIT
