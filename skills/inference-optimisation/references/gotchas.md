# Engine and hardware gotchas

These were found the hard way. Versions matter; re-check on newer releases.

## General

- **A second engine on the same GPU,** or a stray benchmark still running, silently halves results or crashes both. Lock the GPU (`scripts/queue.sh`).
- **Correlate "device lost" crashes with the kernel log before blaming code.** Arc Pro B70 crashes turned out to be PCIe link drops: AER replay timeouts, then link down, 8 times in 3 days. They also spread to other devices on the same root complex.
- **Forced container stops during a long prefill** caused an Intel xe GPU page fault. Always abort, drain, then stop with a timeout.
- **`cap_gib` compares the RSS integer from mode `auto`.** `mem_metal_gib` above the wired limit does not set `MEM_CAP` and does not clear `ok`. `swap_delta_mib` is the last sample minus a sample taken when the watch starts, before the first sleep. `swap_peak_delta_mib` keeps a spike that returns to the baseline. A server that was already loaded is not a load measurement.
- **A `cap_gib` breach flags the run (`MEM_CAP`) and does not stop the server** when the config has no `stop` command. `bench.py` runs that argv only when it is a non-empty list. An empty list does not run. `examples/config-existing-server.json` probes an already-running oMLX server (`mem.sh omlx-server auto`, `cap_gib` 90) and has no `stop`, so the breach is logged and the server keeps running. Add `stop` only when the harness should manage the server. The command should abort, drain, then stop with a timeout, as in `examples/config-sglang-docker.json`. That same `stop` also runs before `launch`.
- **Very large images can crash vision encoders.** Cap the longest edge.
- **Gateway or proxy timeouts** (often 600 s) cut off long-context tests. Test against the engine directly. Retry only on dropped connections, never on timeouts.
- **Shells and agents:** `pkill -f pattern` can kill the shell that runs it, and `pgrep -f` can wait on itself. Kill by PID. On macOS, kill the process group (`kill -- -PGID`). Killing only the parent launcher leaves server workers holding wired memory, and the next run is then measured against a machine that is still full.
- **Agent restarts** kill child processes. Detach long jobs with `nohup bash scripts/queue.sh … > queue.log 2>&1 < /dev/null & disown` and make them resumable. Stock macOS has no `setsid`, and `queue.sh` does not call it. The queue always takes an atomic `mkdir` lock. When `flock` is on `PATH` it also holds `flock`, so the two kinds of caller exclude each other. A holder is live only when `ps` shows that pid is still `queue.sh`. An empty `ps` line is read again. A second empty line takes the lock when `/proc/<pid>/cmdline` cannot be read. On Linux that file keeps the holder live only when it contains `queue.sh`; a readable empty cmdline does not. A missing or empty pid file waits 30 × `sleep 0.01` before it is claimed. A recycled pid of another command is claimed with `rename` and does not wedge the queue. The rename runs only while the waiter holds the sibling `<lock>.d.reclaim` directory. It re-reads the pid there, publishes its own pid before releasing that directory, and recovers a reclaim directory left by a dead reclaimer. That swap is `rename(2)` that fails if the destination exists, including an empty directory, and each attempt uses a new `<dir>.stale.<pid>.<attempt>` name. Exit removes a scratch directory this process created when it does not hold a live `queue.sh`. Each argument writes `runs-<name>-<utc>-<pid>-<pos>.log`, so `base cand base` keeps both controls. The queue exits non-zero if any arm fails.
- **Wait for free memory between configs**, not only for the engine to say the model is unloaded. `/api/ps` can go empty while the allocator still holds the weights, and the next load then fails like a capacity wall. ([sybil-solutions/inference-optimisation-skill#29](https://github.com/sybil-solutions/inference-optimisation-skill/pull/29))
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

- Quantized KV (q8_0) was much slower on one model with few KV layers, and made no meaningful difference on a later llama.cpp run of the same architecture class. Measure it (`levers.md`).
- MTP/draft support can fall below the no-draft baseline on hard prompts, and it can win on an M4 Max. The measured M4 Max case is 128 GiB unified memory, llama.cpp b12359, Qwen3.8-27B Q8_0, 65,536 context, 15.29 → 33.13 tok/s at depth 3, with fresh first-token latency up about 3–4% (`levers.md`, [sybil-solutions/inference-optimisation-skill#8](https://github.com/sybil-solutions/inference-optimisation-skill/pull/8)). Sweep depth per workload.
- An authenticated server (llama.cpp `--api-key`, oMLX with `allow_unauthenticated_inference` off) returns 401 until the bench config sets `api_key_env` to the name of the environment variable that holds the bearer token. On one M4 Max, oMLX 0.8.4 listened on port 8090 with the command column `omlx-server`, and an unauthenticated `GET /v1/models` returned 401. The token is not written into the config, the ledger, or the log. The variable name is not written to the ledger either. Empty or unusable values exit before the run.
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
- **Apple silicon (Metal, unified memory).** Measured on an 8 GB M2 Air, a 16 GB M1 Pro, and a 128 GB M5 Max ([sybil-solutions/inference-optimisation-skill#35](https://github.com/sybil-solutions/inference-optimisation-skill/pull/35)), then checked against a 128 GB M4 Max whose `iogpu.wired_limit_mb` is `92160` (90.00 GiB) and whose llama.cpp `MTL0` pool is 92160 MiB:
  - **Wired cap.** Record `sysctl -n iogpu.wired_limit_mb`. A value of 0 means the macOS default policy: about 67% of RAM on machines with 24 GB or less (~5.33 GiB on 8 GB, ~10.67 GiB on 16 GB) and about 75% on machines with 32 GB or more. [sybil-solutions/inference-optimisation-skill#35](https://github.com/sybil-solutions/inference-optimisation-skill/pull/35)'s 128 GB example of that rule is ~96 GiB. It is not a measured 0-byte cap. A tuned value is `value × 1048576` bytes, and `mem.sh --report` prints it as `wired_limit`. `92160` is 90.00 GiB. On one 128 GB M4 Max the sysctl printed `92160`, and `llama-cli --list-devices` showed `MTL0` at 92160 MiB. Budget that pool. Crossing the cap throws `kIOGPUCommandBufferCallbackErrorOutOfMemory` during prefill while total RAM still looks free (a 3.91 GiB 4-bit model OOM'd at 64K `f16` KV on an 8 GB M2 Air; an 11.66 GB file OOM'd on a 16 GB M1 Pro).
  - **External oMLX and `cap_gib`.** `examples/config-existing-server.json` sets `memory.probe` to `mem.sh omlx-server auto` and `cap_gib`, and it has no `stop`. A `cap_gib` breach flags the run (`MEM_CAP`) and does not stop the server. Add `stop` only when the harness should manage the server.
  - **What `mem.sh` reads on Darwin.** `mem.sh [--report] TARGET [auto|unified|metal|telemetry]`. `auto` is per-process RSS and is the figure for a per-process cap (`omlx-server`, `mlx_vlm`, or `inference`). `metal` is system-wide `"In use system memory"`. `unified` is `max(RSS, system Metal)`. Never add RSS and Metal: on that M4 Max, idle oMLX RSS was about 18.5 GiB beside about 2 GiB of In-use memory, and a 4-token chat moved In-use to about 21 GiB while RSS moved about 20 MiB. WindowServer (about 0.94 GiB RSS) is inside the system counter, which is why `metal` and `unified` are the wrong per-process cap. The ioreg command is `ioreg -r -d 1 -c IOAccelerator`. The parser keeps the max of `"In use system memory"=<digits>` (and `"Alloc system memory"=<digits>` when In-use is absent). The IOReport channel id `6442450945` is not a byte value. `vm.swapusage` `used=` is current swap. `vm_stat` Pageouts and Swapouts are cumulative since boot. The watchdog ledger field is `mem_peak_gib` from the `auto` stdout integer. Mode `telemetry` prints `rss_bytes`, `metal_in_use_bytes`, and `swap_used_bytes` as separate keys and does not add them. With `memory.telemetry` true, `mem_metal_gib` and `swap_delta_mib` may appear beside `mem_peak_gib` and are not added into it. Do not point the watchdog at `telemetry` or `--report`. A target that matches nothing in `auto` prints `error` and exits non-zero. `srv` matches none of the server basenames. `mlx_vlm` matches `python -m mlx_vlm.server` and does not match `mlx_lm` or a generic `python`.
  - **Speculation.** Deep drafts lose on bandwidth-limited chips when the verify step widens a MoE's expert union, even at 80–90% acceptance (`levers.md`). They are not a blanket loss on every M4.
  - **Greedy `temperature=0.0` can loop on a thinking model.** On `Gemma 4 26B-A4B`, `T=0.0` ran circular 6,144-token reasoning loops (68.8 vs 90.6 tok/s at the recommended `T=1.0`, `p=0.95`, `k=64`). Use the sampling the model card recommends, and separate a truncation from a quality loss.
  - **Weights and iCloud.** A weight tree under an iCloud-synced `~/Documents` without a `.nosync` suffix can have shards evicted mid-campaign.
  - **oMLX.** `chunked_prefill: true` on oMLX 0.8.4 cut 2-client 56K TTFT from 18.80 s to 2.10 s and dropped 1 of 3 needles on the preempted prompt. Re-run concurrent needle recall after any scheduling change. Separately, oMLX 0.8.4 regressed a 320B SSD-offloaded `GLM-5.3-Flash` full-32K decode from 48.1 to 11.8 tok/s versus 0.8.0. Pin the engine build and A/B an upgrade against the previous one. A single content-bearing SSE event is `COALESCED` and is dropped (`methodology.md`); the 863,388 tok/s case was oMLX 0.8.2, one minor version before 0.8.4. Prefill probes send `temperature` 0.0. `--long` uses the config temperature, which is 0.0 only when the key is absent, so a thinking model that loops at greedy decoding needs an explicit temperature for the long run and will still see 0.0 on the prefill calls. The needle search includes `reasoning_content`. Greedy `T=0` loops are still a real failure mode on some models (Gemma on the M1 Pro notes in [sybil-solutions/inference-optimisation-skill#35](https://github.com/sybil-solutions/inference-optimisation-skill/pull/35)).
- **NVIDIA Ampere has no FP8 units;** INT4 (AWQ/GPTQ/EXL) wins when bandwidth-bound. A dtype the card cannot execute natively (NVFP4 on `sm_86`) is a dequant cost, not a bandwidth saving. ([sybil-solutions/inference-optimisation-skill#29](https://github.com/sybil-solutions/inference-optimisation-skill/pull/29))
- **Hybrid GDN/SSM state dtype:** fp16 state produced `!!!` garbage on one SGLang XPU build, while another engine stored it in fp16 without issue. Verify output after changing the state dtype.

## Qwen4-35B-A3B

- **DSpark is not Qwen4.** DSpark is a speculative drafter used by other models. Qwen4's extra block is Lightning MTP (`mtp_num_hidden_layers` 1). The skill's "n-gram" speculative method is a llama.cpp drafter. Qwen4's n-gram table is a per-layer embedding on every forward, including with MTP off.
- **DSA `index_cache_freq` is not QSA.** That oMLX knob is DeepSeek Sparse Attention. Qwen4 QSA is in-layer block compression (`indexer_compress_ratio` 4, budget 2048). There is no runtime override of `indexer_budget` in the 0.8.5 settings that were checked.
- **`hc_count` is not `layer_visit_multiplier`.** Four gated residual streams do not mean the weights are read four times. Leave the multiplier at 1.
- **Do not put the PLE table in `dense_gb` or `experts_gb`.** It is a row gather (~20B BF16, smaller once quantized). Mapped BF16 on MLX 0.32.5 was about 71 GB active where eager BF16 was about 112 GB. Those figures are decimal GB from a machine where page cache did not compete with a 90 GiB cap. Quantized and transformed FP8 tables stay eager. Faulted mmap still occupies unified memory.
- **Homebrew oMLX 0.8.4 cannot load this model.** Need ≥ 0.8.5. The tag's dashboard oQ path ignores per-model `trust_remote_code`. A self-run quant also needs the post-tag tokenizer forward fix. Build Metal kernels or Lightning MTP stays off.
- **mlx-vlm 0.8.3 listens on port 8080, not 8090.** It can load official BF16. It cannot run this head's MTP (`qwen4_moe` is not registered for MTP), cannot load mlx-lm 4-bit packs, and issue #2905 means tool calls never reach the model. Do not use it as the tools gate. `examples/config-qwen4-mlx-vlm.json` is the BF16 check and has no `stop`.
- **Keep the SSD cache directory isolated.** `--paged-ssd-cache-dir` is per campaign. This class of Mac already accumulates GDN sidecars for other models under `~/.omlx/cache`.
- **A single SSE event is still `COALESCED`.** Several tokens inside one MTP event are the same unmeasurable shape as the oMLX 0.8.2 `!` flood. One answer event that carries more than one content token is `COALESCED` even when reasoning arrived in earlier events. Several answer events, even with more than one token each, stay in the median. `thinking_truncated` is a budget hit inside reasoning with empty content. `thinking_truncated` and `MIXED_DECODE` are dropped from the median, and a run is not ok while any c1 rep carries either flag. `fail_on_cached_prefill` fails a cold prefill arm when any `prefill_*_cached_tokens` is greater than 0. It defaults off.
- **Published tok/s are not this M4 Max.** An M5 Ultra oQ4e figure, or an M5 Max MTP acceptance, is a different machine. Do not import it as a ceiling.
