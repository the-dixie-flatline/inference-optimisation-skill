# Prompt: run an inference hill-climb with the `inference-optimisation` skill

Paste the block below as the task for a coding agent with shell access on the machine that serves the model. Fill in the `<…>` fields first. Delete lines that don't apply.

---

You are optimising the serving speed of a local LLM on this machine. Use the `inference-optimisation` skill. If your harness doesn't load skills, read `skills/inference-optimisation/SKILL.md` now, and read its `references/` files when the skill points to them. Follow its ground rules exactly.

## Target

- **Model:** `<model name / repo @ revision>`, quantization `<e.g. EXL3 4bpw / GGUF Q4_K_M / AWQ / FP8 / MLX 4-bit>`
- **Engine:** `<vLLM / SGLang / llama.cpp / TabbyAPI / MLX-LM / oMLX / …>`
- **Current launch:** `<command, or "the server on http://127.0.0.1:8090">`. For an oMLX server that requires a key, set `api_key_env` to the environment-variable name (for example `OMLX_API_KEY`). Do not paste the token into the config or this prompt.
- **Hardware:** `<GPU(s), memory, unified or discrete>`. On Apple Silicon, record the engine's Metal pool and `sysctl -n iogpu.wired_limit_mb`. A value of 0 is the macOS default policy. A tuned value such as `92160` is 90.00 GiB.
- **Metrics to maximise, in priority order:** `<e.g. c1 decode tok/s, c4 aggregate decode, prefill tok/s at 4K/32K/256K, KV capacity, startup time, TTFT>`
- **Hard constraints:**
  - memory cap `<the engine's reported pool, e.g. 90 GiB on a 128 GB M4 Max whose wired limit is 92160>`;
  - context `<e.g. 262,144 tokens>` that must stay stable;
  - concurrency `<N>` users at full context;
  - quality `<lossless only | labelled lossy trades allowed (e.g. int8 prefill)>`.
- **Stretch goal from the user:** `<e.g. "100 tok/s c1">`. Check it against the ceiling and report honestly.

## How to manage the work

1. **Set up and measure.**
   - Set up the experiment directory: `PLAN.md`, `THEORY.md`, `configs/`, `ledger.jsonl`, `best-config.json`.
   - Inventory the machine, and measure real bandwidth and matmul throughput.
   - Compute the ceilings with `scripts/ceiling.py` and write them to `THEORY.md`. For a looped model, set `layer_visit_multiplier` (Inkling 2 Mini is `(12 + 12 × 3) / 24 = 2`). Draft weights are once per step. Recurrent state defaults to two times the state size per verified token per stream.
   - Measure the baseline with `scripts/bench.py`. On Darwin, the memory probe for a per-process cap is `mem.sh` with target `omlx-server` (or `inference`) and mode `auto`. Do not add RSS and Metal, and do not use the target `srv`.
2. **Loop:**
   - Pick the lever with the biggest expected gain, using the lever order in `SKILL.md` and the evidence in `references/levers.md`.
   - Make exactly one change in a new config.
   - Run it between two controls with `scripts/queue.sh ctl cand ctl`.
   - Accept it only if it beats both neighbouring controls, clears the A/A floor from `python3 scripts/bench.py aa ledger.jsonl --name PREFIX --metric c1_decode` (at least 5 rows; the floor is never negative), and regresses nothing by more than about 3%. Log the numbers and the reason in `PLAN.md`.
   - Never rerun something `PLAN.md` already rejected without a new reason.
3. **Gate every new best:**
   - long-context needle retrieval at ~50%, then ~100% of the context;
   - a concurrent full-length soak if the KV pool is sized for N users;
   - a greedy equivalence check for changes claimed to be lossless.
4. **Safety, always:**
   - one GPU job at a time;
   - an AC power and performance-profile guard;
   - the memory watchdog on (Darwin per-process cap: `mem.sh omlx-server auto`);
   - drain requests before stopping a server, never force-kill mid-batch;
   - detach long queues with `nohup bash scripts/queue.sh … > queue.log 2>&1 < /dev/null & disown`. Do not use `setsid`; stock macOS does not have it, and `queue.sh` does not call it.
5. **Credentials:** if a sudo password or token is needed, ask once, through your harness's secret mechanism. Store it in a mode-600 file and never print it, commit it, or put its path in anything published. For a bearer token, put only the environment-variable name in `api_key_env`.
6. **Cadence:** if told "don't stop", keep looping. When three levers in a row land inside noise, write a STATUS/plateau section in `PLAN.md` and keep going at a slower cadence: profile, then try kernel-level levers. Otherwise, hand back at the plateau.
7. **Afterwards:** restore the best server on its usual port, unless the user asked for the GPU to be freed.

## How to report

Every report, whether progress or final, starts with this table:

| Metric | Baseline | Now | Ceiling | How measured |
|---|---:|---:|---:|---|
| c1 decode | | | | median of N, thinking on/off, prompt panel, temperature |
| cN decode | | | | wall-clock aggregate |
| Prefill 4K / 32K / long | | | | cold unique prompt, prompt_tokens ÷ TTFT |
| KV capacity | | | | tokens, and N × context proven by soak |
| Startup / TTFT | | | | |
| Peak memory | | | | Linux: driver residency + anon. Darwin per-process cap: `mem.sh` `auto` RSS, not RSS added to Metal, vs the reported pool |

Then:

- **What got the gains,** one line each, with the measured effect.
- **What limits further gains,** with evidence: profile numbers, acceptance by depth, percentage of ceiling.
- **Known limitations,** e.g. decode stalls during a long prefill.
- **System state you changed:**
  - power profile;
  - running containers;
  - uncommitted code;
  - branches that must not be deleted;
  - files to clean up.
- **What you did *not* verify.**

Rules for the report:

- Use medians, not best runs. Label single runs.
- Never mix numbers from different harnesses without saying which is which.
- If asked to publish, follow `references/publishing.md`:
  - land the code on a pinned commit;
  - build cleanly from pins;
  - run the acceptance gates;
  - prove the clean build matches the best;
  - grep for secrets;
  - open a PR from the current main.

## When the user says "take it down" or "free the GPU"

1. Abort and drain requests.
2. Stop the server.
3. Confirm no model processes remain and the GPU is idle.
4. Stop any loop.
5. Mention any power profile or setting that is still changed.
