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
`extra_body` is merged first and cannot turn off `max_tokens`, `stream`, or usage streaming.
A run is ok only when every c1 rep is accepted. LOOP, DEGENERATE, COALESCED (a single content-bearing
SSE event, even if usage arrives later), and IMPLAUSIBLE samples are dropped from the median.

Measurements (token counts come from the server's usage stats, never from streamed chunks):
  startup_s, ttft_short_ms, c1_decode (median of accepted --reps samples), c1_all, c1_samples,
  cN_aggregate (wall clock), cN_per_stream, prefill_<L> (prompt_tokens / TTFT on a unique cold prompt),
  prefill_<L>_tokens (actual usage prompt_tokens), long-context needle retrieval (--long),
  cached_tokens (sum of non-negative cache hits) and cached_token_rate (cached/prompt where both exist),
  mem_peak_gib, flags (LOOP, DEGENERATE, COALESCED, IMPLAUSIBLE, REQ_FAIL, ON_BATTERY, MEM_CAP).
Results are appended to ledger.jsonl. A failed run exits non-zero.
The server is left running after a run (the next run's launch stops it first); stop it yourself when done.
A `cap_gib` breach logs MEMORY CAP EXCEEDED, adds MEM_CAP, and marks the run not ok. It runs `stop`
only when that value is a non-empty argv. An absent key or an empty list does not run. `examples/config-existing-server.json` has a probe and `cap_gib` and no `stop`,
so a breach flags the run (`MEM_CAP`) and does not stop the server. Add `stop` only when the harness
should manage the server. The same `stop` runs before `launch`.

`aa` reads a ledger of back-to-back runs of one unchanged config and prints the noise floor: how often a
no-change run beats both neighbours, and the margin a real win has to clear before "beats both controls" means anything.
The floor is never negative (0 when no middle run beat its better neighbour). Failed rows stay in ledger order
and are not paired with the runs on either side.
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
import urllib.parse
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


_CACHE_FIELDS = ("cached_tokens", "cache_read_input_tokens", "prompt_cache_hit_tokens")


def _nonneg_int(value):
    number = _as_int(value)
    if number is None or number < 0:
        return None
    return number


def _cached_in(mapping):
    """First non-negative cache count among the known field names, or None."""
    if not isinstance(mapping, dict):
        return None
    for name in _CACHE_FIELDS:
        if name not in mapping:
            continue
        number = _nonneg_int(mapping.get(name))
        if number is not None:
            return number
    return None


def cached_tokens_from(usage):
    """Prefix-cache hits from an OpenAI-style usage object.

    oMLX and current OpenAI put the count at prompt_tokens_details.cached_tokens.
    ``cache_read_input_tokens`` and ``prompt_cache_hit_tokens`` count when those
    fields are absent. A top-level field is the fallback. Negative counts are ignored.
    The nested object wins when it actually carries a non-negative count.
    """
    if not isinstance(usage, dict):
        return None
    nested = _cached_in(usage.get("prompt_tokens_details"))
    if nested is not None:
        return nested
    return _cached_in(usage)


def _merge_usage(previous, incoming):
    """Fold a later SSE usage chunk without erasing an earlier cache count.

    A chunk that omits prompt_tokens_details must not replace a cached count
    already seen. Negative counts are not stored.
    """
    if not isinstance(incoming, dict):
        return dict(previous) if isinstance(previous, dict) else {}
    base = dict(previous) if isinstance(previous, dict) else {}
    merged = dict(base)
    merged.update(incoming)
    prior = cached_tokens_from(base)
    if prior is not None and cached_tokens_from(incoming) is None:
        details = merged.get("prompt_tokens_details")
        details = dict(details) if isinstance(details, dict) else {}
        details["cached_tokens"] = prior
        merged["prompt_tokens_details"] = details
    return merged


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


def measure_sample(t0, t_first, t_end, text, usage, content_events=1):
    """Turn one streamed completion into a sample.

    Raises ValueError when the server did not report prompt_tokens and completion_tokens.
    A completion dumped in a single content-bearing SSE event is coalesced: the rate
    kept for the median is None. That stays true when the usage frame arrives later
    than MIN_DECODE_WINDOW, which is how a one-chunk dump was scored as a real decode.
    Several content events inside a short window stay measurable; raw_decode is recorded
    either way so a dropped sample can still be inspected.
    """
    if not isinstance(usage, dict):
        usage = {}
    ct = _as_int(usage.get("completion_tokens"))
    pt = _as_int(usage.get("prompt_tokens"))
    if ct is None or pt is None:
        raise ValueError("completion missing token usage")
    if t_first is None:
        t_first = t_end
    try:
        events = int(content_events)
    except (TypeError, ValueError):
        events = 1
    window = t_end - t_first
    raw = ((ct - 1) / window) if ct > 1 and window > 0 else None
    coalesced = bool(ct > 1 and events <= 1)
    return {
        "ttft": t_first - t0,
        "decode": None if coalesced else raw,
        "raw_decode": None if raw is None else round(raw, 2),
        "completion_tokens": ct,
        "prompt_tokens": pt,
        "cached_tokens": cached_tokens_from(usage),
        "wall": t_end - t0,
        "t0": t0,
        "t_end": t_end,
        "text": text,
        "decode_window": window,
        "content_events": events,
        "coalesced": coalesced,
    }


def assess_sample(sample, max_tps):
    """Flags for one sample, and the decode rate to keep in a median (None when it must be dropped)."""
    flags = []
    text = sample.get("text") or ""
    if sample.get("coalesced"):
        flags.append("COALESCED")
    if degenerate(text, completion_tokens=sample.get("completion_tokens")):
        flags.append("DEGENERATE")
    if looping(text):
        flags.append("LOOP")
    decode = sample.get("decode")
    if decode is not None and decode > max_tps:
        flags.append("IMPLAUSIBLE")
    excluded = any(name in flags for name in ("COALESCED", "DEGENERATE", "LOOP", "IMPLAUSIBLE"))
    accepted = None if excluded or decode is None else round(float(decode), 2)
    return flags, accepted


class AuthError(Exception):
    """HTTP 401 or 403. The message names api_key_env and never the token or response body."""

    def __init__(self, status, env_name):
        self.status = status
        self.env_name = env_name or ""
        shown = self.env_name or "(unset)"
        super().__init__("HTTP %s from the server; check api_key_env %s" % (status, shown))


def _origin(url):
    parts = urllib.parse.urlsplit(url)
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    if parts.port is not None:
        port = parts.port
    elif scheme == "https":
        port = 443
    else:
        port = 80
    return (scheme, host, port)


def _drop_auth(req):
    for attr in ("headers", "unredirected_hdrs"):
        bag = getattr(req, attr, None)
        if not isinstance(bag, dict):
            continue
        for key in list(bag.keys()):
            if str(key).lower() == "authorization":
                del bag[key]


class _StripAuthOnCrossHostRedirect(urllib.request.HTTPRedirectHandler):
    """Drop Authorization when a redirect leaves the original scheme/host/port."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = urllib.request.HTTPRedirectHandler.redirect_request(
            self, req, fp, code, msg, headers, newurl)
        if new is None:
            return None
        old_url = getattr(req, "full_url", None) or req.get_full_url()
        new_url = getattr(new, "full_url", None) or new.get_full_url()
        if _origin(old_url) != _origin(new_url):
            _drop_auth(new)
        return new


class Server:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base = cfg.get("base_url", "http://127.0.0.1:8000").rstrip("/")
        self.auth = _bearer_headers(cfg)
        self.opener = urllib.request.build_opener(_StripAuthOnCrossHostRedirect)
        self._tokenize_attempt = None
        self._tokenize_unsupported = False

    def _open(self, req, timeout):
        try:
            return self.opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as err:
            code = err.code
            try:
                err.close()
            except Exception:
                pass
            path = urllib.parse.urlparse(getattr(req, "full_url", "") or "").path
            if code in (401, 403):
                raise AuthError(code, self.cfg.get("api_key_env") or "") from None
            raise ValueError("HTTP %s from %s" % (code, path or req.full_url)) from None

    def get(self, path, timeout=5):
        req = urllib.request.Request(self.base + path, headers=dict(self.auth))
        with self._open(req, timeout) as response:
            return json.loads(response.read() or b"{}")

    def healthy(self):
        try:
            return bool(self.get("/v1/models").get("data"))
        except AuthError:
            raise
        except Exception:
            return False

    def chat(self, prompt, max_tokens, temperature=None, timeout=7200):
        """Stream one chat completion. Returns ttft, decode tok/s, and server usage counts.

        `max_tokens`, `stream`, and usage streaming are applied after `extra_body`, so a
        caller cannot turn those off. Speed probes use a fixed budget; they do not wait
        for a natural stop.
        """
        body = {
            "model": self.cfg["model"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.cfg.get("temperature", 0.6) if temperature is None else temperature,
        }
        extra = self.cfg.get("extra_body") or {}
        if isinstance(extra, dict):
            body.update(extra)
        body["max_tokens"] = max_tokens
        body["stream"] = True
        options = body.get("stream_options")
        options = dict(options) if isinstance(options, dict) else {}
        options["include_usage"] = True
        body["stream_options"] = options
        headers = {"Content-Type": "application/json"}
        headers.update(self.auth)
        req = urllib.request.Request(
            self.base + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers=headers)
        t0 = time.monotonic()
        t_first = None
        text = []
        usage = {}
        content_events = 0
        try:
            with self._open(req, timeout) as response:
                for raw in response:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    ev = json.loads(data)
                    if isinstance(ev.get("usage"), dict):
                        usage = _merge_usage(usage, ev["usage"])
                    event_has_content = False
                    for choice in ev.get("choices") or []:
                        delta = choice.get("delta") or {}
                        piece = (delta.get("content") or "") + (
                            delta.get("reasoning_content") or delta.get("reasoning") or "")
                        if piece:
                            event_has_content = True
                            if t_first is None:
                                t_first = time.monotonic()
                            text.append(piece)
                    if event_has_content:
                        content_events += 1
        except AuthError:
            raise
        except urllib.error.URLError:
            raise ValueError("request failed for /v1/chat/completions") from None
        return measure_sample(t0, t_first, time.monotonic(), "".join(text), usage, content_events)

    def token_count(self, text, timeout=120):
        """Token count for `text` from the server's tokenize endpoint, or None if it has none.

        Tries the oMLX/vLLM shapes (POST /tokenize and /v1/tokenize, messages or prompt) and the
        llama.cpp shape ({"content": ...} -> {"tokens": [...]}). The first shape that returns a
        count is reused. A miss is remembered so later documents fall back without another probe.
        """
        if self._tokenize_unsupported:
            return None
        attempts = self._tokenize_attempt or _TOKENIZE_ATTEMPTS
        saw_auth = None
        for path, kind in attempts:
            try:
                payload = self._post_json(path, _tokenize_payload(self.cfg.get("model"), kind, text), timeout)
            except AuthError as err:
                saw_auth = err
                continue
            except Exception:
                continue
            count = token_count_from_payload(payload)
            if count is None or count <= 0:
                continue
            self._tokenize_attempt = ((path, kind),)
            return count
        if self._tokenize_attempt:
            return None
        self._tokenize_unsupported = True
        if saw_auth is not None:
            log("tokenize endpoint returned HTTP %s; check api_key_env %s" % (
                saw_auth.status, saw_auth.env_name or "(unset)"))
            return None
        log("tokenize endpoint unavailable; sizing prompts at %.1f tokens/word" % WORD_TOKENS)
        return None

    def _post_json(self, path, payload, timeout):
        headers = {"Content-Type": "application/json"}
        headers.update(self.auth)
        req = urllib.request.Request(
            self.base + path, data=json.dumps(payload).encode("utf-8"), headers=headers)
        with self._open(req, timeout) as response:
            raw = response.read()
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))


def _token_rejected(key):
    """True for a blank token or one that could inject header lines."""
    if key.strip() == "":
        return True
    for ch in key:
        if ord(ch) < 32 or ord(ch) == 127:
            return True
    return False


def _bearer_headers(cfg):
    """Authorization header from cfg['api_key_env'], or {} when that name is unset.

    Exits when the name is set but the variable is missing, empty, whitespace-only,
    or contains control characters. The token is not logged.
    """
    name = cfg.get("api_key_env") or ""
    if not name:
        return {}
    if name not in os.environ:
        sys.exit("api_key_env is set but $%s is empty" % name)
    key = os.environ.get(name)
    if key is None or key == "":
        sys.exit("api_key_env is set but $%s is empty" % name)
    if _token_rejected(key):
        sys.exit("api_key_env $%s is not a usable token" % name)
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


def _longest_run(compact):
    best = 1 if compact else 0
    run = 1
    for index in range(1, len(compact)):
        if compact[index] == compact[index - 1]:
            run += 1
            if run > best:
                best = run
        else:
            run = 1
    return best


def degenerate(text, min_chars=16, dominant=0.85, completion_tokens=None):
    """Degenerate-output flag for responses that have no words.

    looping() only sees word n-grams, so a flood of '!' characters sails through it.
    Whitespace-only and empty bodies with completion_tokens > 1 are the same failure.
    A pure single-character run is flagged from 8 characters up, so ``!`` * 15 counts
    even though it is shorter than `min_chars`. The check is the run ratio (the whole
    compact string is one repeated character), not a 1- or 2-character alphabet: a
    banner underline or a binary string uses few code points without being one glyph
    repeated. `dominant` is retained so older callers keep working; a 0.85 character
    share false-flags those strings, so it is not the gate.
    """
    del min_chars, dominant  # run ratio replaced the alphabet and 85% share tests
    ct = _as_int(completion_tokens)
    body = text or ""
    if ct is not None and ct > 1 and not body.strip():
        return True
    compact = "".join(ch for ch in body if not ch.isspace())
    if len(compact) < 8:
        return False
    if len(set(compact)) != 1:
        return False
    return _longest_run(compact) / float(len(compact)) >= 1.0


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
    for _ in range(8):
        if counted is None or counted <= 0 or target <= 0:
            break
        if abs(counted - target) <= target * 0.05:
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
    return prompt, codes, {
        "source": _size_source(counted, target),
        "tokenizer_tokens": counted,
        "n_words": n_words,
    }


def _size_source(counted, target):
    """'tokenize' only when the endpoint's count landed within 5% of the target."""
    if counted is None:
        return "estimate"
    if target <= 0:
        return "tokenize" if counted == 0 else "tokenize-unconverged"
    if abs(counted - target) <= target * 0.05:
        return "tokenize"
    return "tokenize-unconverged"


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
                if proc.returncode != 0:
                    continue
                b = int(proc.stdout.strip() or 0)
            except Exception:
                continue
            self.peak = max(self.peak, b)
            if b > cap and not self.tripped:
                self.tripped = True
                log("MEMORY CAP EXCEEDED: %.1f GiB > %.1f GiB" % (b / 2 ** 30, cap / 2 ** 30))
                self.on_trip()


def _note_cached(bucket, value):
    number = _nonneg_int(value)
    if number is not None:
        bucket.append(number)


def _note_rate(pairs, cached, prompt):
    cached_n = _nonneg_int(cached)
    prompt_n = _nonneg_int(prompt)
    if cached_n is None or prompt_n is None:
        return
    pairs.append((cached_n, prompt_n))


def _cached_rate(pairs):
    """sum(cached) / sum(prompt) over samples that reported both, or None."""
    if not pairs:
        return None
    prompt_total = sum(prompt for _cached, prompt in pairs)
    if prompt_total <= 0:
        return None
    return round(sum(cached for cached, _prompt in pairs) / float(prompt_total), 4)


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
        while True:
            try:
                if srv.healthy():
                    break
            except AuthError as err:
                res.update(ok=False, error=str(err))
                flags.append("AUTH")
                return finish(res, flags, watch)
            if time.monotonic() > deadline or (watch and watch.tripped):
                res.update(ok=False, error="server did not become healthy")
                return finish(res, flags, watch)
            time.sleep(1)
        res["startup_s"] = round(time.monotonic() - t0, 1)
        log("healthy after", res["startup_s"], "s")
    else:
        try:
            up = srv.healthy()
        except AuthError as err:
            res.update(ok=False, error=str(err))
            flags.append("AUTH")
            return finish(res, flags, watch)
        if not up:
            sys.exit("server not reachable and no launch command given")
        if watch:
            watch.start()
    max_tps = float(cfg.get("max_plausible_tps", DEFAULT_MAX_TPS))
    cached_seen = []
    rate_pairs = []
    c1 = []
    try:
        srv.chat("Say hello.", 16)  # warm-up (not measured)
        ready = srv.chat("Reply with the single word: ready", 8)
        res["ttft_short_ms"] = round(ready["ttft"] * 1000, 1)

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
            if any(name in sample_flags for name in ("DEGENERATE", "COALESCED", "LOOP", "IMPLAUSIBLE")):
                flag_samples.append({
                    "prompt": i % len(PROMPTS),
                    "chars": len(sample["text"]),
                    "head": sample["text"][:120],
                    "flags": sample_flags,
                })
            c1_cached.append(sample["cached_tokens"])
            _note_cached(cached_seen, sample["cached_tokens"])
            _note_rate(rate_pairs, sample["cached_tokens"], sample["prompt_tokens"])
            c1_samples.append({
                "decode": accepted,
                "raw_decode": sample.get("raw_decode"),
                "prompt_tokens": sample["prompt_tokens"],
                "completion_tokens": sample["completion_tokens"],
                "cached_tokens": sample["cached_tokens"],
                "coalesced": bool(sample["coalesced"]),
                "content_events": sample.get("content_events"),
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
                _note_rate(rate_pairs, sample["cached_tokens"], sample["prompt_tokens"])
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
            _note_rate(rate_pairs, sample["cached_tokens"], sample["prompt_tokens"])
            log("prefill ~%s" % length, res["prefill_%s" % length], "tok/s over", actual, "tokens",
                "sized via", info["source"])

        if long_ctx:
            prompt, codes, info = sized_document(srv, long_ctx, seed=7)
            sample = srv.chat(prompt, 256, temperature=cfg.get("temperature", 0.0))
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
            _note_rate(rate_pairs, sample["cached_tokens"], sample["prompt_tokens"])
            log("long", res["long"])
        res["cached_tokens"] = sum(cached_seen) if cached_seen else None
        res["cached_token_rate"] = _cached_rate(rate_pairs)
        res["ok"] = len(c1) >= reps
    except Exception as e:
        res.update(ok=False, error="%s: %s" % (type(e).__name__, e))
        flags.append("REQ_FAIL")
        if cached_seen and "cached_tokens" not in res:
            res["cached_tokens"] = sum(cached_seen)
        if "cached_token_rate" not in res:
            res["cached_token_rate"] = _cached_rate(rate_pairs)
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


def _floor_points(vals):
    """(value, ok, line) in ledger order. A bare number is an ok sample."""
    points = []
    for index, item in enumerate(vals):
        if isinstance(item, dict) and ("ok" in item or "value" in item):
            value = item.get("value")
            ok = bool(item.get("ok")) and isinstance(value, (int, float)) and not isinstance(value, bool)
            line = item.get("line", index + 1)
            points.append((value, ok, line))
        else:
            ok = isinstance(item, (int, float)) and not isinstance(item, bool)
            points.append((item, ok, index + 1))
    return points


def noise_floor(vals):
    """How often an unchanged series beats both neighbours, and the margin that clears those false wins.

    `vals` is one metric from consecutive runs of the same config, in run order. Entries may be
    numbers or ``{"value", "ok", "line"}`` rows. A triplet that contains a failed row is skipped;
    neighbours are never paired across that gap. `floor_pct` is the largest *positive* win over
    the better neighbour, in percent, or 0 when no middle run beat its better neighbour.
    """
    points = _floor_points(vals)
    n = len(points)
    ok_vals = [value for value, ok, _line in points if ok]
    med = quantile(ok_vals, 0.5) if ok_vals else None
    spread = None
    if ok_vals and med:
        spread = 100.0 * (quantile(ok_vals, 0.9) - quantile(ok_vals, 0.1)) / med
    elif ok_vals and med == 0:
        spread = 0.0
    wins = []
    over = []
    compared = 0
    for index in range(1, n - 1):
        left, mid, right = points[index - 1], points[index], points[index + 1]
        if not (left[1] and mid[1] and right[1]):
            continue
        compared += 1
        if mid[0] > left[0] and mid[0] > right[0]:
            wins.append(mid[2])
        den = max(left[0], right[0])
        if den > 0:
            over.append(mid[0] / float(den) - 1.0)
    positive = [item for item in over if item > 0]
    if positive:
        floor = 100.0 * max(positive)
    elif n >= 3:
        floor = 0.0
    else:
        floor = None
    return {
        "runs": n,
        "median": med,
        "min": min(ok_vals) if ok_vals else None,
        "max": max(ok_vals) if ok_vals else None,
        "spread_p10_p90_pct": spread,
        "triplets": max(0, n - 2),
        "compared": compared,
        "false_wins": len(wins),
        "false_win_runs": list(wins),
        "floor_pct": floor,
    }


def _fmt_num(value):
    if value is None:
        return 0.0
    return value


def format_noise_floor(summary, metric):
    if summary["runs"] < 3:
        return "need at least 3 runs to compare neighbours (found %s)" % summary["runs"]
    compared = summary.get("compared", summary["triplets"])
    floor = summary["floor_pct"]
    if floor is None:
        floor = 0.0
    if compared:
        win_pct = 100.0 * summary["false_wins"] / compared
        win_line = (
            "no-change runs that beat both neighbours: %d of %d (%.0f%%; chance alone gives about 33%%)"
            % (summary["false_wins"], compared, win_pct))
    else:
        win_line = (
            "no-change runs that beat both neighbours: 0 of 0 "
            "(no comparable triplet; failed rows were not paired across)")
    lines = [
        "%d runs of the same config, %s: median %.2f (min %.2f, max %.2f, p10-p90 spread %.1f%%)" % (
            summary["runs"], metric, _fmt_num(summary["median"]), _fmt_num(summary["min"]),
            _fmt_num(summary["max"]), _fmt_num(summary["spread_p10_p90_pct"])),
        win_line,
        "noise floor (largest no-change win over the better neighbour): %.2f%%" % floor,
    ]
    if summary["false_wins"] == 0:
        lines.append("no no-change run beat its better neighbour")
    elif floor > 0:
        recommend = math.ceil(floor * 10) / 10.0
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
    widths = [max(len(key), 14) for key in keys]
    print("name".ljust(24) + "".join(key.rjust(width) for key, width in zip(keys, widths)) + "  flags")
    for row in rows:
        cells = "".join(str(row.get(key, "-"))[:width].rjust(width) for key, width in zip(keys, widths))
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
    kept = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not str(row.get("name", "")).startswith(name):
                continue
            value = row.get(metric)
            ok = bool(row.get("ok")) and isinstance(value, (int, float)) and not isinstance(value, bool)
            kept.append({"value": value, "ok": ok, "line": line_no})
    if len(kept) < 5:
        print("need at least 5 runs with %s (found %d); 10 or more is better" % (metric, len(kept)),
              file=sys.stderr)
        return 1
    summary = noise_floor(kept)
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
