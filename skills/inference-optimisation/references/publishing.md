# Qualifying and publishing a tuned recipe

A tuned config is only useful if someone else can rebuild it and get the same result.

## 1. Land the code

- Commit kernel and engine-plugin changes to a branch of a public repo. A published build must fetch a pinned commit, never a local patch or a dirty tree.
- Put data files the config needs (draft vocabularies, configs) in the recipe source. Copy them into the image.

## 2. Pin and build cleanly

- **Pin everything:**
  - the base image by digest;
  - the engine and kernel source by commit (on Apple Silicon, the llama.cpp build number or the OMLX version, and A/B that pin against the previous one);
  - Python packages by version (fail the build if `pip freeze` differs);
  - weights by repository revision.
- **Build from a clean checkout of the exact recipe commit.** Keep the build log as evidence.
- **Build every library with the same flags you benchmarked.** Never load two builds of the same op library in one process.

## 3. Write the launch exactly as benchmarked

- Copy the environment and arguments from the best config, then diff them mechanically. Change nothing "while you're there".
- Make advertised numbers true. If a registry derives KV capacity as `ctx × seqs (+ margin)`, set the engine's pool to that value. Note any difference from what you soak-tested.

## 4. Acceptance gates (all required, on the clean build)

1. **Load:** the server becomes healthy, and `/v1/models` lists the model.
2. **Chat:** a short answer with a stop finish.
3. **Reasoning:** thinking separated from content, with the correct answer.
4. **Tools:** a full round trip. The model calls the tool, receives the result, and quotes a code from it.
5. **Context:** needles at about 50% of the window and then at about 100%, answered exactly. Same two depths as the hill-climb gate.
6. **Speed:** single-user decode over the first 30 s after the first token, with no output cap, counted with the server tokenizer, above a floor.
- Also check **vision** if the model has it, plus a **concurrent full-length soak** if the recipe advertises N users at full context.
- Gate the same config more than once if acceptance ramps up (draft methods with warm-up). Never publish a "validated" result from a single wave.
- Record peak memory. On Linux unified memory that is driver residency plus anonymous memory, with DRM sizes in the unit the kernel printed. On Darwin the per-process figure is `mem.sh <server> auto` (RSS). Do not add it to system Metal. `metal` and `unified` include WindowServer. Write `iogpu.wired_limit_mb` from `mem.sh --report` and the engine's reported Metal pool next to the cap. A value of 0 is the macOS default policy. A 128 GB machine is not automatically a 96 GiB pool: one M4 Max printed `92160`, which is 90.00 GiB. The ledger column `mem_peak_gib` is the probe stdout only. Optional `mem_metal_gib` and `swap_delta_mib` (from `mem.sh` telemetry) sit beside it and are not added in.
- **Qwen4-35B-A3B.** Pin oMLX ≥ 0.8.5 (0.8.4 cannot load it). Pin mlx-vlm ≥ 0.8.3 only for a BF16 mmap check: port 8080, MTP off for `qwen4_moe`, and do not pass the tools gate on 0.8.3 (mlx-vlm #2905: tool calls never reach the model). Record `reasoning_effort` (`off`, `none`, `low`, `medium`, `high`, `xhigh`, `max`, or a number in [0, 0.99]) and the card sampler. Qwen4 non-thinking stays the string `off` with `enable_thinking` false; a numeric `0.0` can still think. `extra_body` wins and is checked again, so an extra `0.0` replaces top-level `off` on the wire. Inkling-2-Mini-Unbound's card think level is the number `0.9` (`examples/config-inkling-unbound.json`); the string `high` is a different JSON value (the template maps that string to 0.9). Inkling `none`, `off`, and `0.0` still emit reasoning, so `thinking_truncated` on that arm is a budget hit inside reasoning (`gotchas.md`). Harness `mtp_depth` is config intent under that key. `omlx_knob` names `mtp_fixed_depth` and the ledger does not write that live key. `mtp_mode` is `unknown` because the bench does not GET settings. On oMLX, a null server `mtp_fixed_depth` is adaptive. A cold prefill with `prefill_*_cached_tokens` above 0 is not a cold arm (`fail_on_cached_prefill`). Split reasoning and content in the ledger before calling the reasoning gate passed.
- If the recipe's speed depends on a prefix cache, publish the per-phase lists (`prefill_<L>_cached_tokens`, `long.cached_tokens`). The top-level `cached_tokens` is the sum of non-negative hits across the run. A cold run and a cache-hit run stay in separate ledger rows. An omitted field is not a zero.
- Re-run the needle after an engine bump or a chunked-prefill change. An oMLX 0.8.4 scheduling change cut TTFT and dropped a needle (`gotchas.md`).

## 5. Prove the published build equals the best

- Run your harness back to back on the clean build and your hill-climb best image, against interleaved controls. They should match within noise.
- If they don't, find the difference before publishing.

## 6. Publish

- **Branch from the current main.** Squash-merged repos don't contain your old branch history.
- **Keep any branch that holds a pinned build commit alive.** Deleting it breaks reproducibility, unless the commit is also reachable from main or a PR ref.
- **Evidence to commit:**
  - the gate run JSON;
  - the rendered launch and its hash;
  - build and server logs;
  - memory samples;
  - the vision response;
  - the check and test logs;
  - the experiment log (`PLAN.md`, `THEORY.md`, ledger).
- **Grep the bundle** for secrets, credential-file paths, tokens, personal emails and home-directory usernames before pushing. A bench config may name `api_key_env`. It must not contain the key, and the ledger does not store the variable name either. The environment variable stays on the machine that runs the server.
- **State in the README** which numbers come from the gates and which from the hill-climb harness, and how each was measured.

## 7. Results card or poster (optional)

- Use medians, not best runs, and show honest `was X → now Y (+Z%)` deltas.
- Label cold vs warm and single runs vs medians.
- If you have a house template, change only the values. Render headless:
  ```bash
  chromium --headless=new --force-device-scale-factor=2 --window-size=1024,574 --screenshot=out.png file://$PWD/card.html
  ```
