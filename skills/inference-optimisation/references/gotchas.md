# Engine and hardware gotchas

These were found the hard way. Versions matter; re-check on newer releases.

## General

- **A second engine on the same GPU,** or a stray benchmark still running, silently halves results or crashes both. Lock the GPU (`scripts/queue.sh`).
- **Correlate "device lost" crashes with the kernel log before blaming code.** Arc Pro B70 crashes turned out to be PCIe link drops: AER replay timeouts, then link down, 8 times in 3 days. They also spread to other devices on the same root complex.
- **Forced container stops during a long prefill** caused an Intel xe GPU page fault. Always abort, drain, then stop with a timeout.
- **Very large images can crash vision encoders.** Cap the longest edge.
- **Gateway or proxy timeouts** (often 600 s) cut off long-context tests. Test against the engine directly. Retry only on dropped connections, never on timeouts.
- **Shells and agents:** `pkill -f pattern` can kill the shell that runs it, and `pgrep -f` can wait on itself. Kill by PID. On macOS, kill the process group (`kill -- -PGID`). Killing only the parent launcher leaves server workers holding wired memory, and the next run is then measured against a machine that is still full.
- **Agent restarts** kill child processes. Detach long jobs with `nohup bash scripts/queue.sh … > queue.log 2>&1 < /dev/null & disown` and make them resumable. `setsid` is not on stock macOS. `queue.sh` locks with `flock` when that command exists, and with an atomic `mkdir` (the holder's pid is recorded, and a dead pid is taken over) otherwise. Each argument gets its own log, so `base cand base` keeps both controls.
- **Wait for free memory between configs**, not only for the engine to say the model is unloaded. `/api/ps` can go empty while the allocator still holds the weights, and the next load then fails like a capacity wall. ([upstream PR #29](https://github.com/sybil-solutions/inference-optimisation-skill/pull/29))
- **A model with a draft or MTP head cannot be a bandwidth control.** It decodes several tokens per forward pass. See `methodology.md`.

## vLLM

- Prefix caching may be off by default for hybrid (SSM/GDN) models. Enable it and check `cached_tokens`.
- On Intel XPU, only `FULL_DECODE_ONLY` graphs worked. Piecewise capture failed with `UR_RESULT_ERROR_OUT_OF_RESOURCES`, and so did dynamic per-batch draft length, which forces piecewise graphs.
- With MTP, streaming sends several tokens per chunk. Use usage stats for token counts.
- mmap loading can be very slow; use `--safetensors-load-strategy eager`.
- On unified memory, `gpu_memory_utilization` is compared against free host RAM, and values near 0.985 are refused.

## SGLang

- **Speculative-decoding acceptance counters** update only when a request finishes.
- **Hybrid models need `--max-mamba-cache-size`** large enough for N requests plus speculative state. Otherwise concurrency silently stays at 1. A value of 4 was too small for even one request with speculation.
- **The XPU backend (0.5.x) had several bugs, patched in a plugin:**
  - verify was greedy-only at any temperature;
  - a stale GDN wrapper;
  - CUDA-only guards on mamba scatter;
  - missing fp8 descale in extend;
  - an fp8 Q cast in decode.
  - Prefill graphs are not supported by the XPU attention backend.
- **`--num-continuous-decode-steps` had no effect** with speculative decoding on.
- **Shared-expert fusion** is only enabled for some backends.
- **Large prefill-graph captures (2,048 tokens) used 6.3 GB and crashed;** capture up to 256–512.

## llama.cpp / GGML

- Quantized KV (q8_0) was much slower on one model with few KV layers, and made no meaningful difference on a later llama.cpp run of the same architecture class. Measure it (`references/levers.md`).
- MTP/draft support can fall below the no-draft baseline on hard prompts, and it can win on an M4 Max. The measured M4 Max case is llama.cpp b12359, Qwen3.8-27B Q8_0, 65,536 context, 15.29 → 33.13 tok/s at depth 3 (`references/levers.md`, [upstream PR #8](https://github.com/sybil-solutions/inference-optimisation-skill/pull/8)). Sweep depth per workload.
- An authenticated server (llama.cpp `--api-key`, OMLX with `allow_unauthenticated_inference` off) returns 401 until the bench config sets `api_key_env` to the name of the environment variable that holds the bearer token. The value is not written into the config or the ledger.
- Check work-group sizes in backend kernels: a work-group of 1 in a SYCL copy kernel cost 7.8×.

## ExLlama / TabbyAPI

- On ROCm, HIP graphs leaked until crash. Disabling them was stable at 115.6 tok/s.
- A busy host CPU costs GPU decode on laptops: 107 → 75 tok/s.

## Hardware

- **Intel Xe (Arc), PyTorch XPU:**
  - `torch.topk` segfaulted on wide inputs (above about 2–8K). Use staged top-k or Gumbel-max with `multinomial`.
  - Split-K partial stores need uncached stores plus a clean fence on Xe3.
  - `UR_RESULT_ERROR_OUT_OF_RESOURCES` means too-large or piecewise graphs.
- **Intel integrated GPUs and other unified-memory devices:** GPU memory is invisible to cgroups; see `methodology.md`. Battery and power profiles move results 8–10%.
- **Apple silicon (Metal, unified memory).** Measured on an 8 GB M2 Air, a 16 GB M1 Pro, and a 128 GB M5 Max ([upstream PR #35](https://github.com/sybil-solutions/inference-optimisation-skill/pull/35)), then checked against a 128 GB M4 Max whose llama.cpp pool was 90 GiB:
  - **Wired cap.** Record `sysctl -n iogpu.wired_limit_mb`. A default of 0 means macOS applies its own cap: about 67% of RAM on machines with 24 GB or less (~5.33 GiB on 8 GB, ~10.67 GiB on 16 GB) and about 75% on machines with 32 GB or more. PR #35's 128 GB example of that rule is ~96 GiB. Budget the pool the engine reports. On one 128 GB M4 Max, `llama-cli --list-devices` showed `MTL0` with a 90 GiB pool (92,160 MiB). Crossing the cap throws `kIOGPUCommandBufferCallbackErrorOutOfMemory` during prefill while total RAM still looks free (a 3.91 GiB 4-bit model OOM'd at 64K `f16` KV on an 8 GB M2 Air; an 11.66 GB file OOM'd on a 16 GB M1 Pro).
  - **What `mem.sh` reads on Darwin.** `ioreg -r -c IOAccelerator` `"In use system memory"` plus the server process RSS. Watch `vm_stat` swapouts at the same time. The watchdog's byte total is those two. The wired limit and the engine's pool are written next to the cap so a percentage of RAM is not mistaken for the budget.
  - **Speculation.** Deep drafts lose on bandwidth-limited chips when the verify step widens a MoE's expert union, even at 80–90% acceptance (`references/levers.md`). They are not a blanket loss on every M4.
  - **Greedy `temperature=0.0` can loop on a thinking model.** On `Gemma 4 26B-A4B`, `T=0.0` ran circular 6,144-token reasoning loops (68.8 vs 90.6 tok/s at the recommended `T=1.0`, `p=0.95`, `k=64`). Use the sampling the model card recommends, and separate a truncation from a quality loss.
  - **Weights and iCloud.** A weight tree under an iCloud-synced `~/Documents` without a `.nosync` suffix can have shards evicted mid-campaign.
  - **oMLX.** `chunked_prefill: true` on oMLX 0.8.4 cut 2-client 56K TTFT from 18.80 s to 2.10 s and dropped 1 of 3 needles on the preempted prompt. Re-run concurrent needle recall after any scheduling change. Separately, oMLX 0.8.4 regressed a 320B SSD-offloaded `GLM-5.3-Flash` full-32K decode from 48.1 to 11.8 tok/s versus 0.8.0. Pin the engine build and A/B an upgrade against the previous one. A coalesced one-chunk reply is a broken arm (`methodology.md`); the 863,388 tok/s case was oMLX 0.8.2, one minor version before 0.8.4.
- **NVIDIA Ampere has no FP8 units;** INT4 (AWQ/GPTQ/EXL) wins when bandwidth-bound. A dtype the card cannot execute natively (NVFP4 on `sm_86`) is a dequant cost, not a bandwidth saving. ([upstream PR #29](https://github.com/sybil-solutions/inference-optimisation-skill/pull/29))
- **Hybrid GDN/SSM state dtype:** fp16 state produced `!!!` garbage on one SGLang XPU build, while another engine stored it in fp16 without issue. Verify output after changing the state dtype.
