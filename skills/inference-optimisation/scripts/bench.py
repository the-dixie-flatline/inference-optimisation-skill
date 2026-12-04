#!/usr/bin/env python3
"""Engine-agnostic hill-climb benchmark for any OpenAI-compatible server (vLLM, SGLang, llama.cpp server,
TabbyAPI, MLX-LM server, LM Studio, Ollama's /v1, oMLX, ...).

Python 3.9+ and the standard library only.

  python3 bench.py run configs/NAME.json [--long N] [--skip-cN] [--reps 6]
      [--api-key-env VAR] [--max-plausible-tps N]
  python3 bench.py show [ledger.jsonl]
  python3 bench.py aa [ledger.jsonl] [--name PREFIX] [--metric c1_decode]

Config (JSON):
  {
    "name": "ctl-a",                              # unique run name (ledger key)
    "base_url": "http://127.0.0.1:8000",
    "model": "my-model",                           # served model name
    "launch": ["docker", "run", "-d", "..."],      # optional; omit to benchmark an already-running server
    "stop":   ["docker", "stop", "-t", "60", "srv"],  # optional; run after a drain wait
    "health_timeout_s": 900,
    "concurrency": 4,                              # N for the cN test
    "prefill_lengths": [4096, 32768],              # prompt tokens for cold prefill (sized via /tokenize when it exists)
    "extra_body": {"chat_template_kwargs": {"enable_thinking": false}},  # merged into every request
    "temperature": 0.6,
    "memory": {"cap_gib": 46, "probe": ["bash", "mem.sh", "srv"], "interval_s": 3},  # probe prints bytes
    "require_ac": true,                            # refuse to run on battery (Linux / macOS)
    "api_key_env": "MY_SERVER_KEY",                # optional: send Authorization: Bearer $MY_SERVER_KEY
    "max_plausible_tps": 2000                      # decode rates above this are IMPLAUSIBLE and dropped from medians
  }

`api_key_env` is the name of an environment variable, never the token. The value is read at startup and sent
as a bearer header. It is not written to the config file, the ledger, or the log.

Decode speed probes keep a fixed `max_tokens` budget so A/B medians do not depend on how long the model talks.
A natural stop is not required. Server usage stats are required; a response without them fails the run.

Measurements (token counts come from the server's usage stats, never from streamed chunks):
  startup_s, ttft_short_ms, c1_decode (median of accepted --reps samples), c1_all, c1_samples,
  cN_aggregate (wall clock), cN_per_stream, prefill_<L> (prompt_tokens / TTFT on a unique cold prompt),
  prefill_<L>_tokens (actual usage prompt_tokens), long-context needle retrieval (--long),
  cached_tokens (sum of usage prompt_tokens_details.cached_tokens, or top-level cached_tokens),
  mem_peak_gib, flags (LOOP, DEGENERATE, COALESCED, IMPLAUSIBLE, REQ_FAIL, ON_BATTERY, MEM_CAP).
Results are appended to ledger.jsonl. A failed run exits non-zero.
The server is left running after a run (the next run's launch stops it first); stop it yourself when done.

`aa` reads a ledger of back-to-back runs of one unchanged config and prints the noise floor: how often a
no-change run beats both neighbours, and the margin a real win has to clear before "beats both controls" means anything.
"""
import glob
import json
import math
import os
import random
import statistics
import string
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_DECODE_WINDOW = 0.05  # seconds; a shorter decode window is unmeasurable, not fast
DEFAULT_MAX_TPS = 2000  # above this, a decode rate is not a real single-stream measurement
WORD_TOKENS = 1.6  # fallback tokens-per-filler-word when the server has no tokenize endpoint
_TOKENIZE_ATTEMPTS = (
    ("/tokenize", "messages"),
    ("/tokenize", "prompt"),
    ("/v1/tokenize", "messages"),
    ("/v1/tokenize", "prompt"),
    ("/tokenize", "content"),
    ("/v1/tokenize", "content"),
)
PROMPTS = [  # fixed panel: acceptance and speed depend on content, so never randomise these
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]
WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbor violet "
         "candle forest mirror thunder copper meadow lantern").split()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _as_int(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value == int(value):
        return int(value)
    return None


def cached_tokens_from(usage):
    """Prefix-cache hits from an OpenAI-style usage object.

    oMLX 0.8.x and current OpenAI put the count at prompt_tokens_details.cached_tokens.
    Older servers used a top-level cached_tokens. The nested field wins when both are present.
    """
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        nested = _as_int(details.get("cached_tokens"))
        if nested is not None:
            return nested
    return _as_int(usage.get("cached_tokens"))


def token_count_from_payload(payload):
    """Token count from a /tokenize body (vLLM/oMLX `count`, or a llama.cpp `tokens` list)."""
    if not isinstance(payload, dict):
        return None
    for key in ("count", "n_tokens", "token_count"):
        count = _as_int(payload.get(key))
        if count is not None:
            return count
    tokens = payload.get("tokens")
    if isinstance(tokens, list):
        return len(tokens)
    return None


def measure_sample(t0, t_first, t_end, text, usage):
    """Turn one streamed completion into a sample.

    Raises ValueError when the server did not report prompt_tokens and completion_tokens.
    A completion that arrives in one chunk (decode window under MIN_DECODE_WINDOW) is coalesced:
    the rate is None, not (completion_tokens - 1) / microseconds. That is the oMLX 0.8.2 failure
    where 64 '!' characters were scored at hundreds of thousands of tok/s.
    """
    if not isinstance(usage, dict):
        usage = {}
    ct = _as_int(usage.get("completion_tokens"))
    pt = _as_int(usage.get("prompt_tokens"))
    if ct is None or pt is None:
        raise ValueError("completion missing token usage")
    if t_first is None:
        t_first = t_end
    window = t_end - t_first
    coalesced = bool(ct > 1 and window < MIN_DECODE_WINDOW)
    decode = ((ct - 1) / window) if ct > 1 and not coalesced else None
    return {
        "ttft": t_first - t0,
        "decode": decode,
        "completion_tokens": ct,
        "prompt_tokens": pt,
        "cached_tokens": cached_tokens_from(usage),
        "wall": t_end - t0,
        "t0": t0,
        "t_end": t_end,
        "text": text,
        "decode_window": window,
        "coalesced": coalesced,
    }


def assess_sample(sample, max_tps):
    """Flags for one sample, and the decode rate to keep in a median (None when it must be dropped)."""
    flags = []
    text = sample.get("text") or ""
    if sample.get("coalesced"):
        flags.append("COALESCED")
    if degenerate(text):
        flags.append("DEGENERATE")
    if looping(text):
        flags.append("LOOP")
    decode = sample.get("decode")
    if decode is not None and decode > max_tps:
        flags.append("IMPLAUSIBLE")
    excluded = "COALESCED" in flags or "DEGENERATE" in flags or "IMPLAUSIBLE" in flags
    accepted = None if excluded or decode is None else round(float(decode), 2)
    return flags, accepted


class Server:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base = cfg.get("base_url", "http://127.0.0.1:8000").rstrip("/")
        self.auth = _bearer_headers(cfg)
        self._tokenize_attempt = None
        self._tokenize_unsupported = False

    def get(self, path, timeout=5):
        req = urllib.request.Request(self.base + path, headers=dict(self.auth))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            raise ValueError("HTTP %s from %s" % (e.code, path)) from None

    def healthy(self):
        try:
            return bool(self.get("/v1/models").get("data"))
        except Exception:
            return False

    def chat(self, prompt, max_tokens, temperature=None, timeout=7200):
        """Stream one chat completion. Returns ttft, decode tok/s, and server usage counts.

        `max_tokens` is always sent. Speed probes use a fixed budget; they do not wait for a natural stop.
        """
        body = {
            "model": self.cfg["model"],
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": self.cfg.get("temperature", 0.6) if temperature is None else temperature,
        }
        body.update(self.cfg.get("extra_body") or {})
        headers = {"Content-Type": "application/json"}
        headers.update(self.auth)
        req = urllib.request.Request(
            self.base + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers=headers)
        t0 = time.monotonic()
        t_first = None
        text = []
        usage = {}
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    ev = json.loads(data)
                    if ev.get("usage"):
                        usage = ev["usage"]
                    for ch in ev.get("choices") or []:
                        delta = ch.get("delta") or {}
                        piece = (delta.get("content") or "") + (
                            delta.get("reasoning_content") or delta.get("reasoning") or "")
                        if piece:
                            if t_first is None:
                                t_first = time.monotonic()
                            text.append(piece)
        except urllib.error.HTTPError as e:
            raise ValueError("HTTP %s from /v1/chat/completions" % e.code) from None
        except urllib.error.URLError:
            raise ValueError("request failed for /v1/chat/completions") from None
        return measure_sample(t0, t_first, time.monotonic(), "".join(text), usage)

    def token_count(self, text, timeout=120):
        """Token count for `text` from the server's tokenize endpoint, or None if it has none.

        Tries the oMLX/vLLM shapes (POST /tokenize and /v1/tokenize, messages or prompt) and the
        llama.cpp shape ({"content": ...} -> {"tokens": [...]}). The first shape that returns a
        count is reused. A miss is remembered so later documents fall back without another probe.
        """
        if self._tokenize_unsupported:
            return None
        attempts = self._tokenize_attempt or _TOKENIZE_ATTEMPTS
        for path, kind in attempts:
            try:
                payload = self._post_json(path, _tokenize_payload(self.cfg.get("model"), kind, text), timeout)
            except Exception:
                continue
            count = token_count_from_payload(payload)
            if count is None:
                continue
            self._tokenize_attempt = ((path, kind),)
            return count
        if self._tokenize_attempt:
            return None
        self._tokenize_unsupported = True
        log("tokenize endpoint unavailable; sizing prompts at %.1f tokens/word" % WORD_TOKENS)
        return None

    def _post_json(self, path, payload, timeout):
        headers = {"Content-Type": "application/json"}
        headers.update(self.auth)
        req = urllib.request.Request(
            self.base + path, data=json.dumps(payload).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))


def _bearer_headers(cfg):
    """Authorization header from cfg['api_key_env'], or {} when that name is unset.

    Exits when the name is set but the variable is missing or empty. The token is not logged.
    """
    name = cfg.get("api_key_env") or ""
    if not name:
        return {}
    key = os.environ.get(name) or ""
    if not key:
        sys.exit("api_key_env is set but $%s is empty" % name)
    return {"Authorization": "Bearer " + key}


def _tokenize_payload(model, kind, text):
    if kind == "messages":
        return {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "add_generation_prompt": True,
        }
    if kind == "prompt":
        return {"model": model, "prompt": text}
    return {"content": text}


def degenerate(text, min_chars=16, dominant=0.85):
    """Degenerate-output flag for responses that have no words.

    looping() only sees word n-grams, so 64 '!' characters (the oMLX 0.8.2 activation-dtype failure)
    sail through it. A long run of one or two characters, or one character covering `dominant` of
    the non-space text, is the same failure.
    """
    compact = "".join(ch for ch in text if not ch.isspace())
    if len(compact) < min_chars:
        return False
    distinct = len(set(compact))
    if distinct <= 2:
        return True
    top = max(compact.count(ch) for ch in set(compact))
    return top / len(compact) >= dominant


def looping(text, n=8, thresh=0.5):
    """Degenerate-output flag: share of repeated word n-grams."""
    words = text.split()
    grams = [tuple(words[i:i + n]) for i in range(max(0, len(words) - n))]
    return len(grams) > 50 and 1 - len(set(grams)) / len(grams) > thresh


def document(tokens, seed, needles=3, n_words=None):
    """Unique filler document with `needles` retrieval codes at spread depths.

    Word count is `n_words` when given, otherwise `tokens / WORD_TOKENS`. The count the server
    reports as prompt_tokens is what gets recorded; this string is only the request.
    """
    rng = random.Random(seed)
    if n_words is None:
        n_words = int(tokens / WORD_TOKENS)
    n_words = max(0, int(n_words))
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, code in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1)) if n_words else 0
        words.insert(pos, ". The secret code number %d is %s. " % (i + 1, code))
    head = "[doc %s-%s] " % (seed, time.time_ns())  # defeats prefix caching
    question = ("\n\nList every secret code number and its value that appears in the document above. "
                "Answer only with the codes.")
    return head + " ".join(words) + question, codes


def sized_document(srv, tokens, seed, needles=3):
    """Filler document of about `tokens` tokens.

    Uses the server tokenize endpoint when it answers, resizing the filler a few times.
    Otherwise keeps the WORD_TOKENS estimate. `info['source']` is 'tokenize' or 'estimate'.
    `info['tokenizer_tokens']` is the endpoint's count, or None on the estimate path.
    The chat call's usage prompt_tokens is still the actual prompt length to record.
    """
    target = int(tokens)
    n_words = max(needles + 1, int(target / WORD_TOKENS)) if target > 0 else needles + 1
    prompt, codes = document(target, seed, needles=needles, n_words=n_words)
    counted = srv.token_count(prompt) if srv is not None else None
    if counted is None:
        return prompt, codes, {"source": "estimate", "tokenizer_tokens": None, "n_words": n_words}
    for _ in range(6):
        if counted <= 0 or target <= 0:
            break
        if abs(counted - target) <= max(8, int(target * 0.05)):
            break
        scaled = int(n_words * target / float(counted))
        if scaled == n_words:
            scaled = n_words + (1 if counted < target else -1)
        scaled = max(needles + 1, min(scaled, max(target * 4, needles + 1)))
        if scaled == n_words:
            break
        n_words = scaled
        prompt, codes = document(target, seed, needles=needles, n_words=n_words)
        counted = srv.token_count(prompt)
        if counted is None:
            return prompt, codes, {"source": "estimate", "tokenizer_tokens": None, "n_words": n_words}
    return prompt, codes, {"source": "tokenize", "tokenizer_tokens": counted, "n_words": n_words}


def on_ac():
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
            return "AC Power" in out
        vals = []
        for path in glob.glob("/sys/class/power_supply/*/online"):
            with open(path, encoding="utf-8") as handle:
                vals.append(handle.read().strip())
        return not vals or "1" in vals
    except Exception:
        return True


class MemWatch(threading.Thread):
    def __init__(self, mcfg, on_trip):
        super().__init__(daemon=True)
        self.mcfg, self.on_trip, self.peak, self.tripped, self.stop = mcfg, on_trip, 0, False, threading.Event()

    def run(self):
        cap = self.mcfg.get("cap_gib", 1e9) * 2 ** 30
        while not self.stop.wait(self.mcfg.get("interval_s", 3)):
            try:
                proc = subprocess.run(self.mcfg["probe"], capture_output=True, text=True, timeout=30)
                b = int(proc.stdout.strip() or 0)
            except Exception:
                continue
            self.peak = max(self.peak, b)
            if b > cap and not self.tripped:
                self.tripped = True
                log("MEMORY CAP EXCEEDED: %.1f GiB > %.1f GiB" % (b / 2 ** 30, cap / 2 ** 30))
                self.on_trip()


def _note_cached(bucket, value):
    if isinstance(value, int) and not isinstance(value, bool):
        bucket.append(value)


def run(cfg_path, long_ctx=None, skip_cn=False, reps=6, api_key_env=None, max_plausible_tps=None):
    with open(cfg_path, encoding="utf-8") as handle:
        cfg = json.load(handle)
    if api_key_env:
        cfg["api_key_env"] = api_key_env
    if max_plausible_tps is not None:
        cfg["max_plausible_tps"] = max_plausible_tps
    srv = Server(cfg)
    res = {"name": cfg["name"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    flags = []
    if cfg.get("require_ac") and not on_ac():
        sys.exit("refusing to run on battery (require_ac)")

    def stop_server():
        if cfg.get("stop"):
            subprocess.run(cfg["stop"], capture_output=True)

    watch = MemWatch(cfg["memory"], stop_server) if cfg.get("memory", {}).get("probe") else None
    if cfg.get("launch"):
        stop_server()
        t0 = time.monotonic()
        subprocess.run(cfg["launch"], check=True, capture_output=True)
        if watch:
            watch.start()
        deadline = t0 + cfg.get("health_timeout_s", 900)
        while not srv.healthy():
            if time.monotonic() > deadline or (watch and watch.tripped):
                res.update(ok=False, error="server did not become healthy")
                return finish(res, flags, watch)
            time.sleep(1)
        res["startup_s"] = round(time.monotonic() - t0, 1)
        log("healthy after", res["startup_s"], "s")
    else:
        if not srv.healthy():
            sys.exit("server not reachable and no launch command given")
        if watch:
            watch.start()
    max_tps = float(cfg.get("max_plausible_tps", DEFAULT_MAX_TPS))
    cached_seen = []
    try:
        srv.chat("Say hello.", 16)  # warm-up (not measured)
        ready = srv.chat("Reply with the single word: ready", 8)
        res["ttft_short_ms"] = round(ready["ttft"] * 1000, 1)

        c1 = []
        c1_samples = []
        c1_cached = []
        flag_samples = []
        for i in range(reps):
            sample = srv.chat(PROMPTS[i % len(PROMPTS)], 512)
            sample_flags, accepted = assess_sample(sample, max_tps)
            for flag in sample_flags:
                flags.append(flag)
            if accepted is not None:
                c1.append(accepted)
            if "DEGENERATE" in sample_flags or "COALESCED" in sample_flags:
                flag_samples.append({
                    "prompt": i % len(PROMPTS),
                    "chars": len(sample["text"]),
                    "head": sample["text"][:120],
                    "flags": sample_flags,
                })
            c1_cached.append(sample["cached_tokens"])
            _note_cached(cached_seen, sample["cached_tokens"])
            c1_samples.append({
                "decode": accepted,
                "prompt_tokens": sample["prompt_tokens"],
                "completion_tokens": sample["completion_tokens"],
                "cached_tokens": sample["cached_tokens"],
                "coalesced": bool(sample["coalesced"]),
                "decode_window_s": round(sample["decode_window"], 4),
                "flags": sample_flags,
            })
        res["c1_decode"] = round(statistics.median(c1), 2) if c1 else None
        res["c1_all"] = c1
        res["c1_samples"] = c1_samples
        res["c1_cached_tokens"] = c1_cached
        if flag_samples:
            res["flag_samples"] = flag_samples
        log("c1 median", res["c1_decode"], c1)

        n = int(cfg.get("concurrency", 4))
        if n > 1 and not skip_cn:
            with ThreadPoolExecutor(n) as ex:
                streams = list(ex.map(lambda i: srv.chat(PROMPTS[i % len(PROMPTS)], 512), range(n)))
            per_stream = []
            usable = []
            cn_cached = []
            for sample in streams:
                sample_flags, accepted = assess_sample(sample, max_tps)
                for flag in sample_flags:
                    flags.append(flag)
                per_stream.append(accepted)
                cn_cached.append(sample["cached_tokens"])
                _note_cached(cached_seen, sample["cached_tokens"])
                if accepted is not None and sample.get("completion_tokens"):
                    usable.append(sample)
            res["c%d_per_stream" % n] = per_stream
            res["c%d_cached_tokens" % n] = cn_cached
            if usable:
                toks = sum(sample["completion_tokens"] for sample in usable)
                wall = max(sample["t_end"] for sample in usable) - min(sample["t0"] for sample in usable)
                res["c%d_aggregate" % n] = round(toks / wall, 2) if wall > 0 else None
            else:
                res["c%d_aggregate" % n] = None
            log("c%d aggregate" % n, res["c%d_aggregate" % n])

        for length in cfg.get("prefill_lengths", [4096, 32768]):
            prompt, _codes, info = sized_document(srv, length, seed=length)
            sample = srv.chat(prompt, 1, temperature=0.0)
            actual = sample["prompt_tokens"]
            res["prefill_%s" % length] = round(actual / sample["ttft"], 1) if actual and sample["ttft"] else None
            res["prefill_%s_tokens" % length] = actual
            res["prefill_%s_size_source" % length] = info["source"]
            res["prefill_%s_tokenizer_tokens" % length] = info["tokenizer_tokens"]
            res["prefill_%s_cached_tokens" % length] = sample["cached_tokens"]
            _note_cached(cached_seen, sample["cached_tokens"])
            log("prefill ~%s" % length, res["prefill_%s" % length], "tok/s over", actual, "tokens",
                "sized via", info["source"])

        if long_ctx:
            prompt, codes, info = sized_document(srv, long_ctx, seed=7)
            sample = srv.chat(prompt, 256, temperature=0.0)
            sample_flags, accepted = assess_sample(sample, max_tps)
            for flag in sample_flags:
                flags.append(flag)
            found = sum(code in sample["text"] for code in codes)
            actual = sample["prompt_tokens"]
            res["long"] = {
                "prompt_tokens": actual,
                "tokenizer_tokens": info["tokenizer_tokens"],
                "size_source": info["source"],
                "ttft_s": round(sample["ttft"], 1),
                "prefill": round(actual / sample["ttft"], 1) if actual and sample["ttft"] else None,
                "decode": accepted,
                "cached_tokens": sample["cached_tokens"],
                "retrieval": "%d/%d" % (found, len(codes)),
            }
            _note_cached(cached_seen, sample["cached_tokens"])
            log("long", res["long"])
        res["cached_tokens"] = sum(cached_seen) if cached_seen else None
        res["ok"] = bool(c1)
    except Exception as e:
        res.update(ok=False, error="%s: %s" % (type(e).__name__, e))
        flags.append("REQ_FAIL")
        if cached_seen and "cached_tokens" not in res:
            res["cached_tokens"] = sum(cached_seen)
    return finish(res, flags, watch)


def finish(res, flags, watch):
    if watch:
        watch.stop.set()
        res["mem_peak_gib"] = round(watch.peak / 2 ** 30, 2)
        if watch.tripped:
            flags.append("MEM_CAP")
            res["ok"] = False
    if not on_ac():
        flags.append("ON_BATTERY")
        res["ok"] = False
    res["flags"] = sorted(set(flags))
    if "ok" not in res:
        res["ok"] = False
    with open("ledger.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))
    return res


def quantile(values, p):
    ordered = sorted(values)
    if not ordered:
        return None
    k = (len(ordered) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def noise_floor(vals):
    """How often an unchanged series beats both neighbours, and the margin that clears those false wins.

    `vals` is one metric from consecutive runs of the same config, in run order. The middle run of any
    three identical runs is strictly the fastest about one time in three, so 'beats both controls' on
    its own keeps about a third of changes that do nothing. `floor_pct` is the largest such win over
    the better neighbour, in percent. Require a candidate to beat its better control by more than that.
    """
    n = len(vals)
    med = quantile(vals, 0.5) if n else None
    spread = None
    if med:
        spread = 100.0 * (quantile(vals, 0.9) - quantile(vals, 0.1)) / med
    wins = []
    over = []
    for i in range(1, n - 1):
        if vals[i] > vals[i - 1] and vals[i] > vals[i + 1]:
            wins.append(i)
        den = max(vals[i - 1], vals[i + 1])
        if den > 0:
            over.append(vals[i] / den - 1)
    return {
        "runs": n,
        "median": med,
        "min": min(vals) if n else None,
        "max": max(vals) if n else None,
        "spread_p10_p90_pct": spread,
        "triplets": max(0, n - 2),
        "false_wins": len(wins),
        "false_win_runs": [i + 1 for i in wins],
        "floor_pct": (100.0 * max(over) if over else None),
    }


def format_noise_floor(summary, metric):
    if not summary["triplets"]:
        return "need at least 3 runs to compare neighbours (found %s)" % summary["runs"]
    lines = [
        "%d runs of the same config, %s: median %.2f (min %.2f, max %.2f, p10-p90 spread %.1f%%)" % (
            summary["runs"], metric, summary["median"], summary["min"], summary["max"],
            summary["spread_p10_p90_pct"] or 0.0),
        "no-change runs that beat both neighbours: %d of %d (%.0f%%; chance alone gives about 33%%)" % (
            summary["false_wins"], summary["triplets"], 100.0 * summary["false_wins"] / summary["triplets"]),
        "noise floor (largest no-change win over the better neighbour): %.2f%%" % summary["floor_pct"],
    ]
    if summary["floor_pct"] is not None:
        recommend = math.ceil(summary["floor_pct"] * 10) / 10.0
        lines.append(
            "=> accept a candidate only if it beats its better control by more than %.1f%%, "
            "and repeat any win that is close to that" % recommend)
    return "\n".join(lines)


def show(path="ledger.jsonl"):
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    agg = sorted({k for d in rows for k in d if k.startswith("c") and k.endswith("_aggregate")})
    pre = sorted({k for d in rows for k in d if k.startswith("prefill_") and k[8:].isdigit()},
                 key=lambda k: int(k[8:]))
    keys = ["c1_decode", *agg, *pre, "ttft_short_ms", "startup_s", "mem_peak_gib", "cached_tokens"]
    print("name".ljust(24) + "".join(k[:13].rjust(14) for k in keys) + "  flags")
    for row in rows:
        cells = "".join(str(row.get(k, "-"))[:13].rjust(14) for k in keys)
        print(row["name"][:24].ljust(24) + cells + "  " + ",".join(row.get("flags", [])))


def aa(argv):
    """Print the A/A noise floor for consecutive ok ledger rows."""
    name = _opt(argv, "--name", "")
    metric = _opt(argv, "--metric", "c1_decode")
    skip = set()
    for key in ("--name", "--metric"):
        if key in argv:
            i = argv.index(key)
            skip.update((i, i + 1))
    positional = [arg for i, arg in enumerate(argv) if i not in skip and not arg.startswith("-")]
    path = positional[0] if positional else "ledger.jsonl"
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    rows = [row for row in rows
            if str(row.get("name", "")).startswith(name) and row.get("ok") and row.get(metric) is not None]
    if len(rows) < 5:
        print("need at least 5 ok runs with %s (found %d); 10 or more is better" % (metric, len(rows)),
              file=sys.stderr)
        return 1
    summary = noise_floor([row[metric] for row in rows])
    print(format_noise_floor(summary, metric))
    return 0


def _opt(argv, key, default=None):
    if key not in argv:
        return default
    i = argv.index(key)
    if i + 1 >= len(argv):
        sys.exit("%s needs a value" % key)
    return argv[i + 1]


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    else:
        argv = list(argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in ("run", "show", "aa"):
        sys.exit(__doc__)
    if argv[0] == "show":
        show(*(argv[1:2]))
        return 0
    if argv[0] == "aa":
        return aa(argv[1:])
    if len(argv) < 2 or argv[1].startswith("-"):
        sys.exit(__doc__)
    long = _opt(argv, "--long")
    reps = int(_opt(argv, "--reps", 6))
    max_tps = _opt(argv, "--max-plausible-tps")
    result = run(
        argv[1],
        long_ctx=int(long) if long else None,
        skip_cn="--skip-cN" in argv,
        reps=reps,
        api_key_env=_opt(argv, "--api-key-env"),
        max_plausible_tps=float(max_tps) if max_tps is not None else None,
    )
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
