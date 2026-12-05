"""Stdlib tests for the oMLX bench harness. Python 3.9+."""
import importlib.util
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT = os.path.join(ROOT, "skills", "inference-optimisation", "scripts", "bench.py")

_spec = importlib.util.spec_from_file_location("bench_under_test", SCRIPT)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

TOKEN = "unit-test-bearer-token"
GAP = 0.12
GOOD_TEXT = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs."


class ReuseHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _usage(spec):
    prompt = spec["prompt_tokens"]
    completion = spec["completion_tokens"]
    usage = {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}
    style = spec.get("cached_style")
    cached = spec.get("cached", 0)
    if style == "details":
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    elif style == "top":
        usage["cached_tokens"] = cached
    elif style == "both":
        usage["cached_tokens"] = spec.get("cached_top", 1)
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    details = spec.get("usage_details")
    if isinstance(details, dict):
        usage["completion_tokens_details"] = details
    return usage


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"
        wbufsize = 0

        def log_message(self, fmt, *args):
            return

        def setup(self):
            super().setup()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        def _record(self, body):
            state.seen.append({
                "method": self.command,
                "path": self.path.split("?", 1)[0],
                "authorization": self.headers.get("Authorization"),
                "body": body,
            })

        def _json(self, code, obj):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._record(None)
            path = self.path.split("?", 1)[0]
            if path == "/v1/models":
                if state.models_status:
                    self._json(state.models_status, {"error": "denied", "echo": TOKEN})
                    return
                self._json(200, {"data": [{"id": "m", "max_model_len": 8192}]})
                return
            if path == "/v1/chat/completions":
                self._sse(state.default)
                return
            self._json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            body = json.loads(raw.decode("utf-8") or "{}") if raw else {}
            self._record(body)
            path = self.path.split("?", 1)[0]
            if path in ("/tokenize", "/v1/tokenize"):
                self._tokenize(body)
                return
            if path == "/v1/chat/completions":
                if state.redirect_to:
                    self.send_response(302)
                    self.send_header("Location", state.redirect_to)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self._sse(_spec_for(state, body))
                return
            self._json(404, {"error": "not found"})

        def _tokenize(self, body):
            if state.tokenize == "missing":
                self._json(404, {"error": "no tokenizer"})
                return
            if state.tokenize == "unauthorized":
                self._json(401, {"error": "denied", "echo": TOKEN})
                return
            if state.tokenize == "stuck":
                self._json(200, {"count": 1, "tokens": [1], "max_model_len": 8192})
                return
            text = _prompt_text(body)
            count = max(1, len(text) // 4)
            if state.tokenize == "zero-content" and ("messages" in body or "prompt" in body):
                count = 0
            self._json(200, {"count": count, "tokens": [1] * min(count, 8), "max_model_len": 8192})

        def _sse(self, spec):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def emit(obj):
                self.wfile.write(b"data: " + json.dumps(obj).encode("utf-8") + b"\n\n")
                self.wfile.flush()

            content = spec.get("content") or ""
            usage = _usage(spec) if spec.get("usage", True) else None
            gap = spec.get("gap_s") or 0
            reason = spec.get("finish_reason", "length")
            reasoning = spec.get("reasoning") or ""
            if reasoning:
                reasoning_parts = _split_content(reasoning, spec.get("reasoning_events") or 1)
                rstep = (gap / float(len(reasoning_parts) - 1)) if len(reasoning_parts) > 1 and gap else 0
                for index, part in enumerate(reasoning_parts):
                    if index and rstep:
                        time.sleep(rstep)
                    field = spec.get("reasoning_field") or "reasoning_content"
                    emit({"choices": [{"index": 0, "delta": {field: part}, "finish_reason": None}]})
            parts = _split_content(content, spec.get("content_events") or 1)
            step = (gap / float(len(parts) - 1)) if len(parts) > 1 and gap else 0
            for index, part in enumerate(parts):
                if index and step:
                    time.sleep(step)
                emit({"choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}]})
            delay = spec.get("usage_delay") or 0
            if delay:
                time.sleep(delay)
            chunks = spec.get("usage_chunks")
            if chunks:
                last = len(chunks) - 1
                for index, chunk in enumerate(chunks):
                    emit({
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": reason if index == last else None,
                        }],
                        "usage": chunk,
                    })
            else:
                event = {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}
                if usage is not None:
                    event["usage"] = usage
                emit(event)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def _split_content(text, count):
    text = text or ""
    try:
        count = int(count)
    except (TypeError, ValueError):
        count = 1
    count = max(1, count)
    if count == 1 or not text:
        return [text]
    count = min(count, len(text))
    parts = []
    for index in range(count):
        start = int(index * len(text) / count)
        end = int((index + 1) * len(text) / count)
        if end > start:
            parts.append(text[start:end])
    return parts or [text]


def _prompt_text(body):
    if body.get("messages"):
        return body["messages"][-1].get("content") or ""
    if "prompt" in body:
        return body["prompt"] or ""
    return body.get("content") or ""


def _spec_for(state, body):
    if state.fail_usage:
        return {"content": "no usage", "usage": False, "completion_tokens": 4, "prompt_tokens": 4, "gap_s": 0}
    content = ""
    if body.get("messages"):
        content = body["messages"][0].get("content") or ""
    max_tokens = body.get("max_tokens")
    if max_tokens == 1:
        return state.prefill
    if len(content) < 80 and (max_tokens or 0) <= 16:
        return state.tiny
    if state.measured:
        return state.measured.pop(0)
    return state.default


def tiny_spec():
    return {
        "content": "ok",
        "completion_tokens": 1,
        "prompt_tokens": 5,
        "cached": 0,
        "cached_style": "details",
        "gap_s": 0,
        "usage": True,
        "finish_reason": "stop",
    }


def good_spec(**overrides):
    spec = {
        "content": GOOD_TEXT,
        "completion_tokens": 8,
        "prompt_tokens": 42,
        "cached": 15,
        "cached_style": "details",
        "gap_s": GAP,
        "content_events": 8,
        "usage": True,
        "finish_reason": "length",
    }
    spec.update(overrides)
    return spec


def bang_spec():
    return {
        "content": "!" * 64,
        "completion_tokens": 64,
        "prompt_tokens": 42,
        "cached": 4,
        "cached_style": "details",
        "gap_s": 0,
        "usage": True,
        "finish_reason": "length",
    }


def implausible_spec():
    return good_spec(completion_tokens=100000, cached=2, finish_reason="length")


class State(object):
    def __init__(self):
        self.seen = []
        self.measured = []
        self.default = good_spec()
        self.tiny = tiny_spec()
        self.prefill = good_spec(completion_tokens=1, prompt_tokens=111, cached=9, gap_s=0, finish_reason="length")
        self.tokenize = "count"
        self.fail_usage = False
        self.models_status = None
        self.redirect_to = None


class ServerThread(object):
    def __init__(self, state):
        self.httpd = ReuseHTTPServer(("127.0.0.1", 0), make_handler(state))
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return "http://127.0.0.1:%d" % self.port

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)


class BenchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self._cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self._cwd)
        self._servers = []
        self.addCleanup(self._close_servers)

    def _close_servers(self):
        while self._servers:
            self._servers.pop().close()

    def serve(self, state=None):
        state = state or State()
        server = ServerThread(state)
        self._servers.append(server)
        return server, state

    def write_cfg(self, url, **extra):
        cfg = {
            "name": "unit",
            "base_url": url,
            "model": "m",
            "concurrency": 1,
            "prefill_lengths": [],
            "temperature": 0,
        }
        cfg.update(extra)
        path = os.path.join(self.tmp.name, "cfg.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(cfg, handle)
        return path

    def run_bench(self, url, reps=1, extra_argv=None, **cfg_extra):
        path = self.write_cfg(url, **cfg_extra)
        argv = ["run", path, "--reps", str(reps), "--skip-cN"]
        if extra_argv:
            argv.extend(extra_argv)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = bench.main(argv)
        ledger = []
        ledger_path = os.path.join(self.tmp.name, "ledger.jsonl")
        if os.path.exists(ledger_path):
            with open(ledger_path, encoding="utf-8") as handle:
                ledger = [json.loads(line) for line in handle if line.strip()]
        return code, ledger[-1] if ledger else None, buf.getvalue(), path

    def set_env(self, name, value):
        old = os.environ.get(name)
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

        def restore():
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old

        self.addCleanup(restore)

    def test_degenerate_catches_bangs_that_looping_misses(self):
        bangs = "!" * 64
        self.assertTrue(bench.degenerate(bangs))
        self.assertFalse(bench.looping(bangs))
        self.assertFalse(bench.degenerate("!"))
        self.assertFalse(bench.degenerate(GOOD_TEXT))
        self.assertTrue(bench.degenerate("!" * 15))
        self.assertTrue(bench.degenerate(" \n\t", completion_tokens=4))
        self.assertTrue(bench.degenerate("", completion_tokens=2))
        self.assertFalse(bench.degenerate("", completion_tokens=1))
        self.assertFalse(bench.degenerate("   ", completion_tokens=1))
        self.assertFalse(bench.degenerate("Title\n" + ("=" * 40)))
        self.assertFalse(bench.degenerate("1001001110010011"))

    def test_coalesced_bang_excluded_from_median(self):
        state = State()
        state.measured = [good_spec(cached=15), bang_spec()]
        server, state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=2)
        self.assertEqual(code, 1, row)
        self.assertFalse(row["ok"])
        self.assertEqual(len(row["c1_all"]), 1)
        self.assertLess(row["c1_all"][0], bench.DEFAULT_MAX_TPS)
        self.assertEqual(row["c1_decode"], row["c1_all"][0])
        self.assertIn("COALESCED", row["flags"])
        self.assertIn("DEGENERATE", row["flags"])
        self.assertNotIn("IMPLAUSIBLE", row["flags"])
        bad = row["c1_samples"][1]
        self.assertTrue(bad["coalesced"], bad)
        self.assertLess(bad["decode_window_s"], bench.MIN_DECODE_WINDOW, bad)
        self.assertIsNone(bad["decode"])
        self.assertIsNotNone(bad["raw_decode"])
        self.assertIn("DEGENERATE", bad["flags"])
        self.assertIn("COALESCED", bad["flags"])
        self.assertTrue(row["flag_samples"][0]["head"].startswith("!!!!"))
        measured = [item for item in state.seen if item["body"] and item["body"].get("max_tokens") == 512]
        self.assertEqual(len(measured), 2)
        self.assertTrue(all(item["body"]["max_tokens"] == 512 for item in measured))
        self.assertNotIn("stop", [item["body"].get("finish_reason") for item in measured])

    def test_implausible_rate_excluded_from_median(self):
        state = State()
        state.measured = [good_spec(), implausible_spec()]
        server, _state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=2)
        self.assertEqual(code, 1, row)
        self.assertFalse(row["ok"])
        self.assertEqual(len(row["c1_all"]), 1)
        self.assertLess(row["c1_decode"], bench.DEFAULT_MAX_TPS)
        self.assertIn("IMPLAUSIBLE", row["flags"])
        bad = row["c1_samples"][1]
        self.assertIn("IMPLAUSIBLE", bad["flags"])
        self.assertIsNone(bad["decode"])
        self.assertGreaterEqual(bad["decode_window_s"], bench.MIN_DECODE_WINDOW, bad)
        self.assertFalse(bad["coalesced"], bad)
        self.assertNotIn("IMPLAUSIBLE", row["c1_samples"][0]["flags"])

    def test_authorization_header_sent_when_api_key_env_set(self):
        self.set_env("BENCH_TEST_KEY", TOKEN)
        server, state = self.serve()
        cfg = {"model": "m", "base_url": server.url, "api_key_env": "BENCH_TEST_KEY"}
        bench.Server(cfg).chat("Say hello.", 16)
        self.assertTrue(state.seen)
        self.assertTrue(all(item["authorization"] == "Bearer " + TOKEN for item in state.seen))

    def test_authorization_header_omitted_when_unset(self):
        self.set_env("BENCH_TEST_KEY", TOKEN)
        server, state = self.serve()
        bench.Server({"model": "m", "base_url": server.url}).chat("Say hello.", 16)
        self.assertTrue(state.seen)
        self.assertTrue(all(item["authorization"] is None for item in state.seen))

    def test_api_key_cli_does_not_persist_secret(self):
        self.set_env("BENCH_TEST_KEY", TOKEN)
        state = State()
        state.measured = [good_spec()]
        server, state = self.serve(state)
        path = self.write_cfg(server.url)
        with open(path, encoding="utf-8") as handle:
            before = handle.read()
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = bench.main(["run", path, "--reps", "1", "--skip-cN", "--api-key-env", "BENCH_TEST_KEY"])
        with open(path, encoding="utf-8") as handle:
            after = handle.read()
        with open("ledger.jsonl", encoding="utf-8") as handle:
            ledger = handle.read()
        self.assertEqual(code, 0)
        self.assertEqual(before, after)
        self.assertNotIn(TOKEN, before)
        self.assertNotIn(TOKEN, after)
        self.assertNotIn(TOKEN, ledger)
        self.assertNotIn(TOKEN, buf.getvalue())
        authed = [item for item in state.seen if item["path"] == "/v1/chat/completions"]
        self.assertTrue(authed)
        self.assertTrue(all(item["authorization"] == "Bearer " + TOKEN for item in authed))

    def test_empty_api_key_env_exits_without_leaking(self):
        self.set_env("BENCH_EMPTY_KEY", None)
        with self.assertRaises(SystemExit) as caught:
            bench.Server({"model": "m", "base_url": "http://127.0.0.1:9", "api_key_env": "BENCH_EMPTY_KEY"})
        message = str(caught.exception)
        self.assertIn("BENCH_EMPTY_KEY", message)
        self.assertNotIn("Bearer", message)

    def test_cached_tokens_from_prompt_tokens_details(self):
        state = State()
        state.measured = [good_spec(cached=80, cached_style="details", prompt_tokens=55)]
        server, _state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=1)
        self.assertEqual(code, 0, row)
        self.assertEqual(row["c1_samples"][0]["cached_tokens"], 80)
        self.assertEqual(row["c1_cached_tokens"], [80])
        self.assertEqual(row["cached_tokens"], 80)
        self.assertEqual(row["c1_samples"][0]["prompt_tokens"], 55)

    def test_cached_tokens_from_top_level_field(self):
        state = State()
        state.default = good_spec(cached=40, cached_style="top", gap_s=0, completion_tokens=1)
        server, _state = self.serve(state)
        sample = bench.Server({"model": "m", "base_url": server.url}).chat(GOOD_TEXT, 32)
        self.assertEqual(sample["cached_tokens"], 40)
        self.assertEqual(sample["prompt_tokens"], 42)

    def test_nested_cached_tokens_win_over_top_level(self):
        state = State()
        state.default = good_spec(cached=80, cached_style="both", cached_top=3, gap_s=0, completion_tokens=1)
        server, _state = self.serve(state)
        sample = bench.Server({"model": "m", "base_url": server.url}).chat(GOOD_TEXT, 32)
        self.assertEqual(sample["cached_tokens"], 80)

    def test_missing_usage_exits_nonzero(self):
        state = State()
        state.fail_usage = True
        server, _state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=1)
        self.assertEqual(code, 1)
        self.assertFalse(row["ok"])
        self.assertIn("REQ_FAIL", row["flags"])
        self.assertIn("token usage", row["error"])
        self.assertNotIn("c1_decode", row)

    def test_noise_floor_counts_false_wins(self):
        # Middles: 12 beats 10 and 9; 11 beats 9 and 8. Largest margin is 11/9 - 1.
        vals = [10.0, 12.0, 9.0, 11.0, 8.0]
        summary = bench.noise_floor(vals)
        self.assertEqual(summary["runs"], 5)
        self.assertEqual(summary["triplets"], 3)
        self.assertEqual(summary["false_wins"], 2)
        self.assertEqual(summary["false_win_runs"], [2, 4])
        self.assertAlmostEqual(summary["median"], 10.0, places=5)
        self.assertAlmostEqual(summary["floor_pct"], 100.0 * (11.0 / 9.0 - 1.0), places=5)
        text = bench.format_noise_floor(summary, "c1_decode")
        self.assertIn("2 of 3", text)
        self.assertIn("22.22%", text)
        self.assertIn("22.3%", text)
        flat = bench.noise_floor([5.0, 5.0, 5.0, 5.0, 5.0])
        self.assertEqual(flat["false_wins"], 0)
        self.assertAlmostEqual(flat["floor_pct"], 0.0, places=5)

    def test_aa_subcommand_filters_ledger(self):
        rows = []
        for i, value in enumerate([10, 12, 9, 11, 8]):
            rows.append({"name": "aa-%02d" % (i + 1), "ok": True, "c1_decode": value})
        rows.append({"name": "other", "ok": True, "c1_decode": 1000})
        rows.append({"name": "aa-bad", "ok": False, "c1_decode": 1})
        with open("ledger.jsonl", "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = bench.main(["aa", "ledger.jsonl", "--name", "aa", "--metric", "c1_decode"])
        self.assertEqual(code, 0)
        self.assertIn("2 of 3", buf.getvalue())
        self.assertIn("22.22%", buf.getvalue())
        with open("small.jsonl", "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"name": "a", "ok": True, "c1_decode": 1}) + "\n")
        import sys
        stderr = sys.stderr
        sys.stderr = io.StringIO()
        try:
            few = bench.main(["aa", "small.jsonl"])
        finally:
            sys.stderr = stderr
        self.assertEqual(few, 1)

    def test_tokenize_sizes_prompt(self):
        server, state = self.serve()
        _prompt, _codes, info = bench.sized_document(
            bench.Server({"model": "m", "base_url": server.url}), 200, seed=3)
        self.assertEqual(info["source"], "tokenize")
        self.assertIsNotNone(info["tokenizer_tokens"])
        self.assertLessEqual(abs(info["tokenizer_tokens"] - 200), 20)
        self.assertTrue(any(item["path"] in ("/tokenize", "/v1/tokenize") for item in state.seen))
        _prompt, _codes, short = bench.sized_document(
            bench.Server({"model": "m", "base_url": server.url}), 64, seed=64)
        self.assertEqual(short["source"], "tokenize-unconverged")
        self.assertGreater(short["tokenizer_tokens"], 0)

    def test_tokenize_falls_back_to_word_estimate(self):
        state = State()
        state.tokenize = "missing"
        server, state = self.serve(state)
        _prompt, _codes, info = bench.sized_document(
            bench.Server({"model": "m", "base_url": server.url}), 160, seed=1)
        self.assertEqual(info["source"], "estimate")
        self.assertIsNone(info["tokenizer_tokens"])
        self.assertEqual(info["n_words"], max(4, int(160 / bench.WORD_TOKENS)))
        self.assertTrue(any(item["path"] == "/tokenize" for item in state.seen))

    def test_prefill_records_usage_prompt_tokens(self):
        state = State()
        state.measured = [good_spec()]
        state.prefill = good_spec(completion_tokens=1, prompt_tokens=111, cached=9, gap_s=0)
        server, state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=1, prefill_lengths=[256])
        self.assertEqual(code, 0, row)
        self.assertEqual(row["prefill_256_tokens"], 111)
        self.assertEqual(row["prefill_256_size_source"], "tokenize")
        self.assertIsNotNone(row["prefill_256_tokenizer_tokens"])
        self.assertEqual(row["prefill_256_cached_tokens"], 9)
        self.assertEqual(row["c1_cached_tokens"], [15])
        self.assertEqual(row["cached_tokens"], 24)
        tokenize_hits = [item for item in state.seen if item["path"] in ("/tokenize", "/v1/tokenize")]
        self.assertTrue(tokenize_hits)
        self.assertTrue(all(item["authorization"] is None for item in tokenize_hits))

    def test_prefill_estimate_still_records_usage_prompt_tokens(self):
        state = State()
        state.tokenize = "missing"
        state.measured = [good_spec()]
        state.prefill = good_spec(completion_tokens=1, prompt_tokens=111, cached=0, cached_style=None, gap_s=0)
        server, _state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=1, prefill_lengths=[64])
        self.assertEqual(code, 0, row)
        self.assertEqual(row["prefill_64_size_source"], "estimate")
        self.assertIsNone(row["prefill_64_tokenizer_tokens"])
        self.assertEqual(row["prefill_64_tokens"], 111)

    def test_loop_samples_are_excluded_and_fail_the_run(self):
        text = " ".join(["alpha"] * 80)
        self.assertTrue(bench.looping(text))
        flags, accepted = bench.assess_sample({
            "text": text,
            "coalesced": False,
            "decode": 40.0,
            "completion_tokens": 80,
            "prompt_tokens": 10,
        }, 2000)
        self.assertIn("LOOP", flags)
        self.assertNotIn("COALESCED", flags)
        self.assertIsNone(accepted)
        state = State()
        state.measured = [good_spec(
            content=text, completion_tokens=80, prompt_tokens=42, cached=0, content_events=8)]
        server, _state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=1)
        self.assertEqual(code, 1, row)
        self.assertFalse(row["ok"])
        self.assertEqual(row["c1_all"], [])
        self.assertIn("LOOP", row["c1_samples"][0]["flags"])
        self.assertFalse(row["c1_samples"][0]["coalesced"])

    def test_whitespace_and_short_floods_are_degenerate(self):
        for text, tokens in ((" " * 30, 12), ("", 6), ("!" * 15, 15)):
            flags, accepted = bench.assess_sample({
                "text": text,
                "coalesced": False,
                "decode": 20.0,
                "completion_tokens": tokens,
                "prompt_tokens": 8,
            }, 2000)
            self.assertIn("DEGENERATE", flags, text)
            self.assertIsNone(accepted)
        for text in ("Title\n" + ("=" * 40), "1001001110010011", "OK" * 8):
            self.assertFalse(bench.degenerate(text, completion_tokens=40), text)

    def test_fast_multi_event_decode_is_not_coalesced(self):
        usage = {"completion_tokens": 8, "prompt_tokens": 10}
        sample = bench.measure_sample(1000.0, 1000.0, 1000.045, GOOD_TEXT, usage, content_events=8)
        self.assertFalse(sample["coalesced"])
        self.assertAlmostEqual(sample["decode"], 7 / 0.045, places=4)
        self.assertLess(sample["decode"], bench.DEFAULT_MAX_TPS)
        flags, accepted = bench.assess_sample(sample, bench.DEFAULT_MAX_TPS)
        self.assertNotIn("COALESCED", flags)
        self.assertIsNotNone(accepted)
        state = State()
        state.measured = [good_spec(gap_s=0.04, content_events=8, completion_tokens=8)]
        server, _state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=1)
        self.assertEqual(code, 0, row)
        kept = row["c1_samples"][0]
        self.assertEqual(kept["content_events"], 8)
        self.assertFalse(kept["coalesced"])
        self.assertIsNotNone(kept["decode"])
        self.assertNotIn("COALESCED", kept["flags"])

    def test_single_event_with_delayed_usage_is_coalesced(self):
        usage = {"completion_tokens": 64, "prompt_tokens": 10}
        sample = bench.measure_sample(50.0, 50.0, 50.08, "!" * 64, usage, content_events=1)
        self.assertGreater(sample["decode_window"], bench.MIN_DECODE_WINDOW)
        self.assertTrue(sample["coalesced"])
        self.assertIsNone(sample["decode"])
        self.assertIsNotNone(sample["raw_decode"])
        flags, accepted = bench.assess_sample(sample, bench.DEFAULT_MAX_TPS)
        self.assertIn("COALESCED", flags)
        self.assertIsNone(accepted)
        state = State()
        delayed = bang_spec()
        delayed["usage_delay"] = 0.08
        delayed["content_events"] = 1
        state.measured = [delayed]
        server, _state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=1)
        self.assertEqual(code, 1, row)
        bad = row["c1_samples"][0]
        self.assertEqual(bad["content_events"], 1)
        self.assertTrue(bad["coalesced"])
        self.assertIsNone(bad["decode"])
        self.assertIsNotNone(bad["raw_decode"])
        self.assertGreaterEqual(bad["decode_window_s"], bench.MIN_DECODE_WINDOW)

    def test_noise_floor_is_never_negative_and_all_zero_formats(self):
        mono = bench.noise_floor([10, 11, 12, 13, 14])
        self.assertEqual(mono["false_wins"], 0)
        self.assertEqual(mono["floor_pct"], 0.0)
        text = bench.format_noise_floor(mono, "c1_decode")
        self.assertIn("0.00%", text)
        self.assertIn("no no-change run beat its better neighbour", text)
        self.assertNotIn("-7", text)
        zeros = bench.noise_floor([0, 0, 0, 0, 0])
        rendered = bench.format_noise_floor(zeros, "c1_decode")
        self.assertIn("0.00%", rendered)
        self.assertIn("no no-change run beat its better neighbour", rendered)
        self.assertEqual(zeros["floor_pct"], 0.0)

    def test_aa_skips_triplets_that_contain_a_failed_row(self):
        rows = [
            {"name": "aa", "ok": True, "c1_decode": 10},
            {"name": "aa", "ok": False, "c1_decode": 999},
            {"name": "aa", "ok": True, "c1_decode": 12},
            {"name": "aa", "ok": True, "c1_decode": 9},
            {"name": "aa", "ok": True, "c1_decode": 11},
            {"name": "aa", "ok": True, "c1_decode": 8},
            {"name": "other", "ok": True, "c1_decode": 1},
        ]
        with open("ledger.jsonl", "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        summary = bench.noise_floor([
            {"value": 10, "ok": True, "line": 1},
            {"value": 999, "ok": False, "line": 2},
            {"value": 12, "ok": True, "line": 3},
            {"value": 9, "ok": True, "line": 4},
            {"value": 11, "ok": True, "line": 5},
            {"value": 8, "ok": True, "line": 6},
        ])
        self.assertEqual(summary["false_win_runs"], [5])
        self.assertEqual(summary["compared"], 2)
        self.assertAlmostEqual(summary["floor_pct"], 100.0 * (11.0 / 9.0 - 1.0), places=5)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = bench.main(["aa", "ledger.jsonl", "--name", "aa"])
        self.assertEqual(code, 0)
        self.assertIn("1 of 2", buf.getvalue())
        self.assertNotIn("999", buf.getvalue())

    def test_http_401_writes_auth_error_without_the_token(self):
        self.set_env("BENCH_TEST_KEY", TOKEN)
        state = State()
        state.models_status = 401
        server, _state = self.serve(state)
        code, row, out, _path = self.run_bench(server.url, reps=1, api_key_env="BENCH_TEST_KEY")
        self.assertEqual(code, 1)
        self.assertIsNotNone(row)
        self.assertFalse(row["ok"])
        self.assertIn("AUTH", row["flags"])
        self.assertIn("401", row["error"])
        self.assertIn("api_key_env", row["error"])
        self.assertIn("BENCH_TEST_KEY", row["error"])
        self.assertNotIn(TOKEN, row["error"])
        self.assertNotIn(TOKEN, out)
        self.assertNotIn("not reachable", row["error"])
        denied = State()
        denied.models_status = 403
        denied_server, _denied = self.serve(denied)
        code, row, out, _path = self.run_bench(denied_server.url, reps=1, api_key_env="BENCH_TEST_KEY")
        self.assertEqual(code, 1)
        self.assertIn("403", row["error"])
        self.assertIn("api_key_env", row["error"])
        self.assertNotIn(TOKEN, row["error"])
        self.assertNotIn(TOKEN, out)

    def test_whitespace_and_control_api_keys_are_rejected(self):
        self.set_env("BENCH_BLANK_KEY", "   \t")
        with self.assertRaises(SystemExit) as blank:
            bench.Server({"model": "m", "base_url": "http://127.0.0.1:9", "api_key_env": "BENCH_BLANK_KEY"})
        self.assertIn("BENCH_BLANK_KEY", str(blank.exception))
        self.assertIn("not a usable token", str(blank.exception))
        self.assertNotIn("Bearer", str(blank.exception))
        secret = "super-secret-value\r\nX-Injected: 1"
        self.set_env("BENCH_CRLF_KEY", secret)
        with self.assertRaises(SystemExit) as crlf:
            bench.Server({"model": "m", "base_url": "http://127.0.0.1:9", "api_key_env": "BENCH_CRLF_KEY"})
        message = str(crlf.exception)
        self.assertIn("BENCH_CRLF_KEY", message)
        self.assertNotIn("super-secret-value", message)
        self.assertNotIn("X-Injected", message)

    def test_cross_host_redirect_strips_authorization(self):
        self.set_env("BENCH_TEST_KEY", TOKEN)
        origin = State()
        upstream = State()
        upstream_server, upstream = self.serve(upstream)
        origin.redirect_to = upstream_server.url + "/v1/chat/completions"
        origin_server, origin = self.serve(origin)
        bench.Server({
            "model": "m",
            "base_url": origin_server.url,
            "api_key_env": "BENCH_TEST_KEY",
        }).chat("Say hello.", 16)
        self.assertTrue(origin.seen)
        self.assertEqual(origin.seen[0]["authorization"], "Bearer " + TOKEN)
        self.assertTrue(upstream.seen)
        self.assertIsNone(upstream.seen[0]["authorization"])

    def test_tokenize_zero_count_is_a_miss_and_far_counts_are_unconverged(self):
        state = State()
        state.tokenize = "zero-content"
        server, state = self.serve(state)
        _prompt, _codes, info = bench.sized_document(
            bench.Server({"model": "m", "base_url": server.url}), 200, seed=3)
        self.assertEqual(info["source"], "tokenize")
        self.assertGreater(info["tokenizer_tokens"], 0)
        self.assertLessEqual(abs(info["tokenizer_tokens"] - 200), 20)
        bodies = [item["body"] for item in state.seen if item["path"] in ("/tokenize", "/v1/tokenize")]
        self.assertTrue(any("content" in body and "messages" not in body and "prompt" not in body for body in bodies))
        self.assertTrue(any(body.get("messages") or "prompt" in body for body in bodies))
        stuck = State()
        stuck.tokenize = "stuck"
        stuck_server, _stuck = self.serve(stuck)
        _prompt, _codes, far = bench.sized_document(
            bench.Server({"model": "m", "base_url": stuck_server.url}), 500, seed=9)
        self.assertEqual(far["source"], "tokenize-unconverged")
        self.assertEqual(far["tokenizer_tokens"], 1)

    def test_tokenize_401_is_auth_failure_not_unavailable(self):
        self.set_env("BENCH_TEST_KEY", TOKEN)
        state = State()
        state.tokenize = "unauthorized"
        server, _state = self.serve(state)
        buf = io.StringIO()
        with redirect_stdout(buf):
            _prompt, _codes, info = bench.sized_document(
                bench.Server({
                    "model": "m",
                    "base_url": server.url,
                    "api_key_env": "BENCH_TEST_KEY",
                }),
                120,
                seed=2,
            )
        text = buf.getvalue()
        self.assertEqual(info["source"], "estimate")
        self.assertIn("401", text)
        self.assertIn("api_key_env", text)
        self.assertIn("BENCH_TEST_KEY", text)
        self.assertNotIn("unavailable", text)
        self.assertNotIn(TOKEN, text)

    def test_extra_body_cannot_override_budget_or_usage_streaming(self):
        server, state = self.serve()
        bench.Server({
            "model": "m",
            "base_url": server.url,
            "extra_body": {
                "max_tokens": 1,
                "stream": False,
                "stream_options": {"include_usage": False, "continuous_usage_stats": True},
                "temperature": 0.2,
            },
        }).chat("Say hello.", 512)
        body = state.seen[-1]["body"]
        self.assertEqual(body["max_tokens"], 512)
        self.assertIs(body["stream"], True)
        self.assertEqual(body["stream_options"], {"include_usage": True, "continuous_usage_stats": True})

    def test_sse_usage_chunks_keep_cached_tokens_and_rate(self):
        self.assertEqual(bench.cached_tokens_from({"cache_read_input_tokens": 12}), 12)
        self.assertEqual(bench.cached_tokens_from({"prompt_cache_hit_tokens": 7}), 7)
        self.assertIsNone(bench.cached_tokens_from({"cached_tokens": -5}))
        self.assertEqual(
            bench.cached_tokens_from({"cached_tokens": -5, "cache_read_input_tokens": 4}), 4)
        merged = bench._merge_usage(
            {"prompt_tokens": 10, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 30}},
            {"prompt_tokens": 40, "completion_tokens": 8},
        )
        self.assertEqual(bench.cached_tokens_from(merged), 30)
        thinned = bench._merge_usage(
            {
                "completion_tokens": 3,
                "completion_tokens_details": {
                    "reasoning_tokens": 3,
                    "accepted_prediction_tokens": 2,
                    "cached_tokens": 5,
                },
            },
            {"completion_tokens": 12, "completion_tokens_details": {"cached_tokens": 5}},
        )
        self.assertEqual(thinned["completion_tokens_details"]["reasoning_tokens"], 3)
        self.assertEqual(thinned["completion_tokens_details"]["accepted_prediction_tokens"], 2)
        self.assertEqual(thinned["completion_tokens_details"]["cached_tokens"], 5)
        nulled = bench._merge_usage(
            {
                "completion_tokens": 3,
                "completion_tokens_details": {"reasoning_tokens": 3, "mtp_accepted_length": 4},
                "prompt_tokens_details": {"cached_tokens": 30},
            },
            {
                "completion_tokens": 12,
                "completion_tokens_details": {"reasoning_tokens": None},
                "prompt_tokens_details": {"cached_tokens": None},
            },
        )
        self.assertEqual(nulled["completion_tokens_details"]["reasoning_tokens"], 3)
        self.assertEqual(nulled["completion_tokens_details"]["mtp_accepted_length"], 4)
        self.assertEqual(nulled["prompt_tokens_details"]["cached_tokens"], 30)
        zeroed = bench._merge_usage(
            {"completion_tokens_details": {"reasoning_tokens": 3}},
            {"completion_tokens_details": {"reasoning_tokens": 0}},
        )
        self.assertEqual(zeroed["completion_tokens_details"]["reasoning_tokens"], 0)
        state = State()
        state.measured = [good_spec(
            prompt_tokens=40,
            completion_tokens=8,
            usage_chunks=[
                {
                    "prompt_tokens": 10,
                    "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 30},
                },
                {"prompt_tokens": 40, "completion_tokens": 8, "total_tokens": 48},
            ],
        )]
        server, _state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=1)
        self.assertEqual(code, 0, row)
        self.assertEqual(row["c1_samples"][0]["cached_tokens"], 30)
        self.assertEqual(row["c1_cached_tokens"], [30])
        self.assertEqual(row["cached_tokens"], 30)
        self.assertEqual(row["cached_token_rate"], round(30 / 40.0, 4))

    def test_show_prints_full_cached_tokens_header(self):
        with open("ledger.jsonl", "w", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "name": "shown",
                "ok": True,
                "c1_decode": 12.5,
                "cached_tokens": 30,
                "flags": [],
            }) + "\n")
        buf = io.StringIO()
        with redirect_stdout(buf):
            bench.show("ledger.jsonl")
        self.assertIn("cached_tokens", buf.getvalue())
        self.assertIn("mem_metal_gib", buf.getvalue())
        self.assertIn("swap_delta_mib", buf.getvalue())

    def test_memwatch_ignores_nonzero_probe_exit(self):
        failed = bench.MemWatch({
            "probe": [sys.executable, "-c", "print(5000000); raise SystemExit(1)"],
            "interval_s": 0.02,
            "cap_gib": 64,
        }, lambda: None)
        failed.start()
        time.sleep(0.2)
        failed.stop.set()
        failed.join(timeout=2)
        self.assertEqual(failed.peak, 0)
        ok = bench.MemWatch({
            "probe": [sys.executable, "-c", "print(4096)"],
            "interval_s": 0.02,
            "cap_gib": 64,
        }, lambda: None)
        ok.start()
        time.sleep(0.2)
        ok.stop.set()
        ok.join(timeout=2)
        self.assertEqual(ok.peak, 4096)

    def test_long_uses_config_temperature(self):
        state = State()
        state.tokenize = "missing"
        state.measured = [good_spec()]
        server, state = self.serve(state)
        code, _row, _out, _path = self.run_bench(
            server.url, reps=1, extra_argv=["--long", "32"], temperature=0.7, prefill_lengths=[])
        self.assertEqual(code, 0, _row)
        long_calls = [item["body"] for item in state.seen if item["body"] and item["body"].get("max_tokens") == 256]
        self.assertEqual(len(long_calls), 1)
        self.assertEqual(long_calls[0]["temperature"], 0.7)
        bare = State()
        bare.tokenize = "missing"
        bare.measured = [good_spec()]
        bare_server, bare = self.serve(bare)
        path = os.path.join(self.tmp.name, "notemp.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({
                "name": "unit",
                "base_url": bare_server.url,
                "model": "m",
                "concurrency": 1,
                "prefill_lengths": [],
            }, handle)
        with redirect_stdout(io.StringIO()):
            code = bench.main(["run", path, "--reps", "1", "--skip-cN", "--long", "32"])
        self.assertEqual(code, 0)
        long_calls = [item["body"] for item in bare.seen if item["body"] and item["body"].get("max_tokens") == 256]
        self.assertEqual(len(long_calls), 1)
        self.assertEqual(long_calls[0]["temperature"], 0.0)

    def test_sampler_and_thinking_merge_without_clobbering_overrides(self):
        body = bench.chat_request_body({
            "model": "m",
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
            "reasoning_effort": "off",
            "preserve_thinking": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "extra_body": {
                "top_p": 0.5,
                "max_tokens": 1,
                "stream": False,
                "temperature": 0.2,
                "chat_template_kwargs": {"reasoning_effort": "high", "foo": 1},
                "stream_options": {"include_usage": False, "continuous_usage_stats": True},
            },
        }, "hi", 512)
        self.assertEqual(body["temperature"], 0.2)
        self.assertEqual(body["top_p"], 0.5)
        self.assertEqual(body["top_k"], 20)
        self.assertEqual(body["min_p"], 0)
        self.assertEqual(body["presence_penalty"], 1.5)
        self.assertEqual(body["repetition_penalty"], 1.0)
        self.assertEqual(body["max_tokens"], 512)
        self.assertIs(body["stream"], True)
        self.assertEqual(body["stream_options"]["include_usage"], True)
        self.assertEqual(body["stream_options"]["continuous_usage_stats"], True)
        self.assertEqual(body["chat_template_kwargs"], {
            "enable_thinking": False,
            "reasoning_effort": "high",
            "preserve_thinking": True,
            "foo": 1,
        })
        recorded = bench._sampler_from_body(body)
        self.assertEqual(recorded["temperature"], 0.2)
        self.assertEqual(recorded["top_p"], 0.5)
        self.assertIs(recorded["enable_thinking"], False)
        self.assertEqual(recorded["chat_template_kwargs"]["foo"], 1)
        nested = bench.chat_request_body({
            "model": "m",
            "temperature": 0.7,
            "top_p": 0.8,
            "reasoning_effort": "off",
            "chat_template_kwargs": {"nested": {"x": 1, "y": 2}, "enable_thinking": False},
            "extra_body": {
                "temperature": 1.0,
                "top_p": 0.1,
                "chat_template_kwargs": {"reasoning_effort": "xhigh", "nested": {"x": 9}},
            },
        }, "hi", 16)
        self.assertEqual(nested["temperature"], 1.0)
        self.assertEqual(nested["top_p"], 0.1)
        self.assertEqual(nested["chat_template_kwargs"]["nested"], {"x": 9, "y": 2})
        self.assertEqual(nested["chat_template_kwargs"]["reasoning_effort"], "xhigh")
        self.assertIs(nested["chat_template_kwargs"]["enable_thinking"], False)
        nested_sampler = bench._sampler_from_body(nested)
        self.assertEqual(nested_sampler["temperature"], 1.0)
        self.assertEqual(nested_sampler["top_p"], 0.1)
        self.assertEqual(nested_sampler["reasoning_effort"], "xhigh")
        self.assertEqual(nested_sampler["chat_template_kwargs"]["nested"]["y"], 2)
        long_body = bench.chat_request_body({
            "model": "m",
            "temperature": 0.7,
            "top_p": 0.8,
            "extra_body": {"temperature": 1.0, "top_p": 0.1},
        }, "hi", 256, temperature=0.7)
        self.assertEqual(long_body["temperature"], 0.7)
        self.assertEqual(bench._sampler_from_body(long_body)["temperature"], 0.7)
        self.assertEqual(bench._sampler_from_body(long_body)["top_p"], 0.1)
        forced = bench.chat_request_body({
            "model": "m",
            "temperature": 0.7,
            "extra_body": {"temperature": 0.2},
        }, "hi", 1, temperature=0.0)
        self.assertEqual(forced["temperature"], 0.0)
        self.assertEqual(
            bench.chat_request_body({"model": "m", "reasoning_effort": "max"}, "hi", 8)
            ["chat_template_kwargs"]["reasoning_effort"],
            "max",
        )
        self.assertEqual(
            bench.chat_request_body({"model": "m", "reasoning_effort": "medium"}, "hi", 8)
            ["chat_template_kwargs"]["reasoning_effort"],
            "medium",
        )
        with self.assertRaisesRegex(ValueError, "reasoning_effort"):
            bench.chat_request_body({"model": "m", "reasoning_effort": "minimal"}, "hi", 8)
        with self.assertRaisesRegex(ValueError, "top_p"):
            bench.chat_request_body({"model": "m", "top_p": 0}, "hi", 8)

    def test_reasoning_split_truncation_and_multi_event_mtp(self):
        state = State()
        state.measured = [good_spec(
            content="The answer is 4.",
            reasoning="Count the sides of a square.",
            reasoning_events=3,
            content_events=2,
            completion_tokens=12,
            finish_reason="stop",
            usage_details={
                "reasoning_tokens": 7,
                "content_tokens": 5,
                "accepted_prediction_tokens": 8,
                "rejected_prediction_tokens": 4,
            },
        )]
        server, _state = self.serve(state)
        code, row, _out, _path = self.run_bench(
            server.url, reps=1,
            reasoning_effort="high",
            preserve_thinking=True,
            top_p=0.95,
            top_k=20,
            mtp_enabled=True,
            mtp_depth=3,
        )
        self.assertEqual(code, 0, row)
        sample = row["c1_samples"][0]
        self.assertFalse(sample["coalesced"])
        self.assertEqual(sample["content_events"], 5)
        self.assertGreater(sample["reasoning_chars"], 0)
        self.assertGreater(sample["content_chars"], 0)
        self.assertEqual(sample["reasoning_tokens"], 7)
        self.assertEqual(sample["content_tokens"], 5)
        self.assertNotIn("mtp_accepted_length", sample)
        self.assertEqual(sample["accepted_prediction_tokens"], 8)
        self.assertEqual(sample["rejected_prediction_tokens"], 4)
        self.assertEqual(sample["acceptance_rate"], round(8 / 12.0, 4))
        self.assertNotIn("mtp_acceptance_rate", sample)
        self.assertEqual(sample["decode_numerator"], "content")
        self.assertEqual(sample["answer_events"], 2)
        self.assertEqual(sample["reasoning_events"], 3)
        self.assertFalse(sample["coalesced"])
        self.assertFalse(sample["thinking_truncated"])
        self.assertNotIn("COALESCED", sample["flags"])
        self.assertEqual(row["sampler"]["reasoning_effort"], "high")
        self.assertEqual(row["sampler"]["top_p"], 0.95)
        self.assertEqual(row["sampler"]["temperature"], 0)
        self.assertEqual(row["mtp"]["mtp_enabled"], True)
        self.assertEqual(row["mtp"]["mtp_depth"], 3)
        self.assertEqual(row["mtp"]["omlx_knob"], "mtp_fixed_depth")
        self.assertEqual(row["mtp"]["omlx_knob_kind"], "setting-name")
        self.assertEqual(row["mtp"]["mtp_mode"], "unknown")
        self.assertEqual(row["mtp"]["depth_source"], "config")
        self.assertNotIn("mtp_fixed_depth", row["mtp"])
        self.assertNotIn("admin_put", row["mtp"])
        plain = self.run_bench(server.url, reps=1)[1]
        self.assertEqual(plain["sampler"], {"temperature": 0})
        self.assertNotIn("mtp", plain)
        labeled = bench._mtp_record({"mtp_enabled": True, "mtp_depth": 3.0})
        self.assertEqual(labeled["mtp_depth"], 3)
        self.assertNotIn("mtp_fixed_depth", labeled)
        self.assertEqual(labeled["mtp_mode"], "unknown")

        dumped = bench.measure_sample(
            1.0, 1.0, 1.2, "abcd" * 4, {"completion_tokens": 12, "prompt_tokens": 4,
                                        "completion_tokens_details": {"accepted_prediction_tokens": 9}},
            content_events=1, content_text="abcd" * 4, reasoning_text="", max_tokens=12)
        self.assertTrue(dumped["coalesced"])
        self.assertEqual(dumped["accepted_prediction_tokens"], 9)
        self.assertNotIn("mtp_accepted_length", dumped)
        self.assertNotIn("mtp_acceptance_rate", dumped)
        self.assertNotIn("acceptance_rate", dumped)
        self.assertIsNone(dumped["decode"])

        truncated = State()
        truncated.measured = [good_spec(
            content="",
            reasoning="still thinking about the lighthouse",
            reasoning_events=4,
            completion_tokens=8,
            finish_reason="length",
            gap_s=0.4,
            content_events=1,
        )]
        truncated_server, _truncated = self.serve(truncated)
        code, row, _out, _path = self.run_bench(truncated_server.url, reps=1)
        self.assertEqual(code, 1, row)
        self.assertFalse(row["ok"])
        self.assertEqual(row["c1_all"], [])
        sample = row["c1_samples"][0]
        self.assertTrue(sample["thinking_truncated"])
        self.assertEqual(sample["content_chars"], 0)
        self.assertGreater(sample["reasoning_chars"], 0)
        self.assertIn("thinking_truncated", sample["flags"])
        self.assertNotIn("reasoning_tokens", sample)
        self.assertNotIn("COALESCED", sample["flags"])
        self.assertIsNone(sample["decode"])
        self.assertEqual(sample["decode_numerator"], "none")

    def test_fail_on_cached_prefill_is_opt_in(self):
        state = State()
        state.tokenize = "missing"
        server, _state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=1, prefill_lengths=[256])
        self.assertEqual(code, 0, row)
        self.assertEqual(row["prefill_256_cached_tokens"], 9)
        self.assertNotIn("CACHED_PREFILL", row["flags"])
        flagged = State()
        flagged.tokenize = "missing"
        flagged_server, _flagged = self.serve(flagged)
        code, row, _out, _path = self.run_bench(
            flagged_server.url, reps=1, prefill_lengths=[256],
            extra_argv=["--fail-on-cached-prefill"])
        self.assertEqual(code, 1, row)
        self.assertIn("CACHED_PREFILL", row["flags"])
        self.assertFalse(row["ok"])
        self.assertEqual(row["prefill_256_cached_tokens"], 9)
        cold = State()
        cold.tokenize = "missing"
        cold.prefill = good_spec(completion_tokens=1, prompt_tokens=111, cached=0, gap_s=0, finish_reason="length")
        cold_server, _cold = self.serve(cold)
        code, row, _out, _path = self.run_bench(
            cold_server.url, reps=1, prefill_lengths=[256], fail_on_cached_prefill=True)
        self.assertEqual(code, 0, row)
        self.assertEqual(row["prefill_256_cached_tokens"], 0)
        self.assertNotIn("CACHED_PREFILL", row["flags"])

    def test_metal_telemetry_is_not_added_to_rss_peak(self):
        counter = os.path.join(self.tmp.name, "swap.txt")
        with open(counter, "w", encoding="utf-8") as handle:
            handle.write("0\n")
        probe = [
            sys.executable, "-c",
            "path = %r\n"
            "n = int(open(path).read() or '0')\n"
            "open(path, 'w').write(str(n + 1))\n"
            "print('rss_bytes=4096')\n"
            "print('metal_in_use_bytes=2147483648')\n"
            "print('swap_used_bytes=%%d' %% (1048576 * (n + 1)))\n"
            "print('rss_plus_metal_bytes=9999999999')\n" % counter,
        ]
        watch = bench.MemWatch({
            "cap_gib": 90,
            "probe": [sys.executable, "-c", "print(1048576)"],
            "interval_s": 0.02,
            "telemetry_probe": probe,
        }, lambda: None)
        watch.start()
        time.sleep(0.35)
        watch.stop.set()
        watch.join(timeout=2)
        self.assertEqual(watch.peak, 1048576)
        self.assertEqual(watch.metal_peak, 2147483648)
        self.assertGreater(watch.swap_last, watch.swap_first)
        res = {"ok": True}
        with redirect_stdout(io.StringIO()):
            bench.finish(res, [], watch)
        self.assertEqual(res["mem_peak_gib"], round(1048576 / 2 ** 30, 2))
        self.assertEqual(res["mem_metal_gib"], round(2147483648 / 2 ** 30, 2))
        self.assertGreater(res["swap_delta_mib"], 0)
        summed = round((1048576 + 2147483648) / 2 ** 30, 2)
        self.assertNotEqual(res["mem_peak_gib"], summed)
        self.assertNotEqual(res["mem_peak_gib"], res["mem_metal_gib"])

    def test_invalid_sampler_fails_before_a_request(self):
        server, state = self.serve()
        code, row, _out, _path = self.run_bench(server.url, reps=1, reasoning_effort="banana")
        self.assertEqual(code, 1, row)
        self.assertFalse(row["ok"])
        self.assertIn("REQ_FAIL", row["flags"])
        self.assertIn("reasoning_effort", row["error"])
        chats = [item for item in state.seen if item["path"] == "/v1/chat/completions"]
        self.assertEqual(chats, [])

    def test_zero_detail_does_not_mask_a_real_top_level_field(self):
        sample = bench.measure_sample(
            0.0, 1.0, 1.2, "hello",
            {
                "completion_tokens": 4,
                "prompt_tokens": 2,
                "completion_tokens_details": {
                    "accepted_prediction_tokens": 0,
                    "reasoning_tokens": 0,
                },
                "mtp_accepted_length": 5,
                "reasoning_tokens": 9,
            },
            content_events=3,
            content_text="hello",
        )
        self.assertEqual(sample["mtp_accepted_length"], 5)
        self.assertEqual(sample["reasoning_tokens"], 9)
        self.assertEqual(sample["accepted_prediction_tokens"], 0)
        self.assertNotEqual(sample["mtp_accepted_length"], sample["accepted_prediction_tokens"])

    def test_mixed_and_content_decode_stay_out_of_a_clean_median(self):
        mixed = bench.measure_sample(
            0.0, 1.0, 1.5, "thinkanswer",
            {"completion_tokens": 8, "prompt_tokens": 4},
            content_events=4,
            content_text="answer",
            reasoning_text="think",
            t_content=1.2,
            t_reasoning=1.0,
        )
        self.assertTrue(mixed["mixed_decode"])
        self.assertIsNone(mixed["decode"])
        self.assertIsNotNone(mixed["raw_decode"])
        flags, accepted = bench.assess_sample(mixed, bench.DEFAULT_MAX_TPS)
        self.assertIn("MIXED_DECODE", flags)
        self.assertIsNone(accepted)
        split = bench.measure_sample(
            0.0, 1.0, 1.5, "thinkanswer",
            {
                "completion_tokens": 12,
                "prompt_tokens": 4,
                "completion_tokens_details": {"content_tokens": 5, "reasoning_tokens": 7},
            },
            content_events=4,
            content_text="answer",
            reasoning_text="think",
            t_content=1.2,
        )
        self.assertEqual(split["decode_numerator"], "content")
        self.assertAlmostEqual(split["decode"], 4 / 0.3)
        self.assertFalse(split["mixed_decode"])
        implied = bench.measure_sample(
            0.0, 1.0, 1.5, "thinkanswer",
            {
                "completion_tokens": 12,
                "prompt_tokens": 4,
                "reasoning_tokens": 7,
            },
            content_events=4,
            content_text="answer",
            reasoning_text="think",
            t_content=1.2,
        )
        self.assertEqual(implied["decode_numerator"], "content")
        self.assertAlmostEqual(implied["decode"], 4 / 0.3)

    def test_reasoning_field_without_reasoning_content(self):
        state = State()
        state.measured = [good_spec(
            content="done",
            reasoning="thinking",
            reasoning_field="reasoning",
            reasoning_events=2,
            content_events=2,
            completion_tokens=6,
            finish_reason="stop",
            usage_details={"reasoning_tokens": 2, "content_tokens": 4},
        )]
        server, _state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=1)
        self.assertEqual(code, 0, row)
        sample = row["c1_samples"][0]
        self.assertGreater(sample["reasoning_chars"], 0)
        self.assertGreater(sample["content_chars"], 0)
        self.assertEqual(sample["decode_numerator"], "content")

    def test_telemetry_argv_rewrite_and_swap_baseline(self):
        self.assertEqual(
            bench._rewrite_telemetry_argv(["mem.sh", "omlx-server", "auto"]),
            ["mem.sh", "omlx-server", "telemetry"])
        self.assertEqual(
            bench._rewrite_telemetry_argv(["mem.sh", "omlx-server"]),
            ["mem.sh", "omlx-server", "telemetry"])
        self.assertEqual(
            bench._rewrite_telemetry_argv(["mem.sh", "metal"]),
            ["mem.sh", "metal", "telemetry"])
        self.assertEqual(
            bench._rewrite_telemetry_argv(["mem.sh", "omlx-server", "telemetry"]),
            ["mem.sh", "omlx-server", "telemetry"])
        self.assertEqual(
            bench._rewrite_telemetry_argv(["bash", "mem.sh", "mlx_vlm", "auto"]),
            ["bash", "mem.sh", "mlx_vlm", "telemetry"])
        counter = os.path.join(self.tmp.name, "swap-down.txt")
        with open(counter, "w", encoding="utf-8") as handle:
            handle.write("0\n")
        falling = [
            sys.executable, "-c",
            "path = %r\n"
            "n = int(open(path).read() or '0')\n"
            "open(path, 'w').write(str(n + 1))\n"
            "print('rss_bytes=1')\n"
            "print('metal_in_use_bytes=2')\n"
            "print('swap_used_bytes=%%d' %% (1048576 * (5 if n == 0 else 2)))\n" % counter,
        ]
        watch = bench.MemWatch({
            "cap_gib": 90,
            "probe": [sys.executable, "-c", "print(100)"],
            "interval_s": 0.02,
            "telemetry_probe": falling,
        }, lambda: None)
        watch.start()
        time.sleep(0.2)
        watch.stop.set()
        watch.join(timeout=2)
        self.assertEqual(watch.swap_first, 5 * 1048576)
        self.assertEqual(watch.swap_last, 2 * 1048576)
        self.assertEqual(watch.swap_peak, 5 * 1048576)
        res = {"ok": True}
        with redirect_stdout(io.StringIO()):
            bench.finish(res, [], watch)
        self.assertEqual(res["swap_delta_mib"], -3.0)
        self.assertEqual(res["swap_peak_delta_mib"], 0.0)
        failed = bench.MemWatch({
            "cap_gib": 90,
            "probe": [sys.executable, "-c", "print(100)"],
            "interval_s": 0.02,
            "telemetry_probe": [sys.executable, "-c", "raise SystemExit(1)"],
        }, lambda: None)
        failed.start()
        time.sleep(0.12)
        failed.stop.set()
        failed.join(timeout=2)
        self.assertIsNone(failed.metal_peak)
        self.assertEqual(failed.peak, 100)

    def test_cached_prefill_ignores_missing_and_non_integral(self):
        self.assertFalse(bench._cached_prefill_hit({
            "prefill_256_cached_tokens": None,
            "prefill_4096_cached_tokens": 0,
            "c1_cached_tokens": [9],
            "cached_tokens": 4,
        }))
        self.assertFalse(bench._cached_prefill_hit({"prefill_256_cached_tokens": "3"}))
        self.assertFalse(bench._cached_prefill_hit({"prefill_256_cached_tokens": 1.5}))
        self.assertTrue(bench._cached_prefill_hit({"prefill_256_cached_tokens": 1.0}))
        self.assertTrue(bench._cached_prefill_hit({
            "prefill_256_cached_tokens": None,
            "prefill_4096_cached_tokens": 3,
        }))
        state = State()
        state.tokenize = "missing"
        state.prefill = good_spec(
            completion_tokens=1, prompt_tokens=111, cached_style="omit",
            gap_s=0, finish_reason="length")
        server, _state = self.serve(state)
        code, row, _out, _path = self.run_bench(
            server.url, reps=1, prefill_lengths=[256, 512], fail_on_cached_prefill=True)
        self.assertEqual(code, 0, row)
        self.assertIsNone(row["prefill_256_cached_tokens"])
        self.assertIsNone(row["prefill_512_cached_tokens"])
        self.assertNotIn("CACHED_PREFILL", row["flags"])

    def test_one_answer_chunk_after_reasoning_is_coalesced(self):
        sample = bench.measure_sample(
            0.0, 1.0, 10.02, "think answer",
            {
                "completion_tokens": 100,
                "prompt_tokens": 4,
                "completion_tokens_details": {"content_tokens": 30, "reasoning_tokens": 70},
            },
            content_events=21,
            content_text="answer",
            reasoning_text="think",
            t_content=10.0,
            t_reasoning=1.0,
            answer_events=1,
            reasoning_events=20,
        )
        self.assertEqual(sample["decode_numerator"], "content")
        self.assertTrue(sample["coalesced"])
        self.assertIsNone(sample["decode"])
        self.assertEqual(sample["answer_events"], 1)
        flags, accepted = bench.assess_sample(sample, bench.DEFAULT_MAX_TPS)
        self.assertIn("COALESCED", flags)
        self.assertIsNone(accepted)
        implied = bench.measure_sample(
            0.0, 1.0, 10.02, "think answer",
            {"completion_tokens": 100, "prompt_tokens": 4, "reasoning_tokens": 70},
            content_events=21,
            content_text="answer",
            reasoning_text="think",
            t_content=10.0,
            answer_events=1,
            reasoning_events=20,
        )
        self.assertTrue(implied["coalesced"])
        self.assertIsNone(implied["decode"])
        paced = bench.measure_sample(
            0.0, 1.0, 12.0, "think answer",
            {
                "completion_tokens": 100,
                "prompt_tokens": 4,
                "completion_tokens_details": {"content_tokens": 30, "reasoning_tokens": 70},
            },
            content_events=50,
            content_text="answer",
            reasoning_text="think",
            t_content=10.0,
            answer_events=30,
            reasoning_events=20,
        )
        self.assertFalse(paced["coalesced"])
        self.assertAlmostEqual(paced["decode"], 29 / 2.0)
        whole = bench.measure_sample(
            0.0, 1.0, 1.2, "abcd" * 4,
            {"completion_tokens": 12, "prompt_tokens": 4},
            content_events=1,
        )
        self.assertTrue(whole["coalesced"])
        self.assertIsNone(whole["decode"])
        state = State()
        state.measured = [good_spec(
            content="The answer is forty two exactly here.",
            reasoning="still thinking about the lighthouse",
            reasoning_events=4,
            content_events=1,
            completion_tokens=100,
            gap_s=0.3,
            finish_reason="stop",
            usage_details={"content_tokens": 30, "reasoning_tokens": 70},
        )]
        server, _state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=1)
        self.assertEqual(code, 1, row)
        streamed = row["c1_samples"][0]
        self.assertEqual(streamed["answer_events"], 1)
        self.assertGreater(streamed["reasoning_events"], 1)
        self.assertGreater(streamed["content_events"], 1)
        self.assertTrue(streamed["coalesced"])
        self.assertIn("COALESCED", streamed["flags"])
        self.assertIsNone(streamed["decode"])
        self.assertEqual(row["c1_all"], [])

    def test_bogus_reasoning_split_is_mixed(self):
        zero = bench.measure_sample(
            0.0, 1.0, 3.0, "think answer",
            {"completion_tokens": 400, "prompt_tokens": 4, "reasoning_tokens": 0},
            content_events=8,
            content_text="answer",
            reasoning_text="think",
            t_content=1.0,
            answer_events=4,
        )
        self.assertTrue(zero["mixed_decode"])
        self.assertIsNone(zero["decode"])
        self.assertEqual(zero["decode_numerator"], "mixed")
        flags, accepted = bench.assess_sample(zero, bench.DEFAULT_MAX_TPS)
        self.assertIn("MIXED_DECODE", flags)
        self.assertIsNone(accepted)
        equal = bench.measure_sample(
            0.0, 1.0, 3.0, "think answer",
            {
                "completion_tokens": 100,
                "prompt_tokens": 4,
                "content_tokens": 100,
                "reasoning_tokens": 70,
            },
            content_events=8,
            content_text="answer",
            reasoning_text="think",
            t_content=1.0,
            answer_events=4,
        )
        self.assertTrue(equal["mixed_decode"])
        self.assertIsNone(equal["decode"])
        over = bench.measure_sample(
            0.0, 1.0, 3.0, "think answer",
            {
                "completion_tokens": 100,
                "prompt_tokens": 4,
                "completion_tokens_details": {"content_tokens": 80, "reasoning_tokens": 70},
            },
            content_events=8,
            content_text="answer",
            reasoning_text="think",
            t_content=1.0,
            answer_events=4,
        )
        self.assertTrue(over["mixed_decode"])
        agreed = bench.measure_sample(
            0.0, 1.0, 3.0, "think answer",
            {
                "completion_tokens": 100,
                "prompt_tokens": 4,
                "content_tokens": 30,
                "reasoning_tokens": 70,
            },
            content_events=8,
            content_text="answer",
            reasoning_text="think",
            t_content=1.0,
            answer_events=4,
        )
        self.assertFalse(agreed["mixed_decode"])
        self.assertEqual(agreed["decode_numerator"], "content")
        self.assertAlmostEqual(agreed["decode"], 29 / 2.0)

    def test_truncated_think_doc_matches_the_median_rule(self):
        path = os.path.join(ROOT, "skills", "inference-optimisation", "references", "gotchas.md")
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        self.assertNotIn("does not by itself drop the sample", text)
        self.assertIn("dropped from the median", text)
        self.assertIn("a run is not ok while any c1 rep carries either flag", text)

    def test_reasoning_effort_accepts_unbound_numbers_and_none(self):
        off = bench.chat_request_body({"model": "m", "reasoning_effort": "off"}, "hi", 8)
        self.assertEqual(off["chat_template_kwargs"]["reasoning_effort"], "off")
        self.assertIsInstance(off["chat_template_kwargs"]["reasoning_effort"], str)
        none = bench.chat_request_body({"model": "m", "reasoning_effort": "none"}, "hi", 8)
        self.assertEqual(none["chat_template_kwargs"]["reasoning_effort"], "none")
        zero = bench.chat_request_body({"model": "m", "reasoning_effort": 0}, "hi", 8)
        self.assertEqual(zero["chat_template_kwargs"]["reasoning_effort"], 0)
        self.assertIsInstance(zero["chat_template_kwargs"]["reasoning_effort"], int)
        zero_f = bench.chat_request_body({"model": "m", "reasoning_effort": 0.0}, "hi", 8)
        self.assertEqual(zero_f["chat_template_kwargs"]["reasoning_effort"], 0.0)
        self.assertIsInstance(zero_f["chat_template_kwargs"]["reasoning_effort"], float)
        high = bench.chat_request_body({"model": "m", "reasoning_effort": 0.9}, "hi", 8)
        self.assertEqual(high["chat_template_kwargs"]["reasoning_effort"], 0.9)
        self.assertEqual(
            bench.chat_request_body({"model": "m", "reasoning_effort": 0.99}, "hi", 8)
            ["chat_template_kwargs"]["reasoning_effort"],
            0.99,
        )
        self.assertEqual(bench._sampler_from_body(high)["reasoning_effort"], 0.9)
        self.assertEqual(bench._sampler_from_body(off)["reasoning_effort"], "off")
        self.assertEqual(
            bench.chat_request_body({"model": "m", "reasoning_effort": "medium"}, "hi", 8)
            ["chat_template_kwargs"]["reasoning_effort"],
            "medium",
        )
        self.assertEqual(
            bench.chat_request_body({"model": "m", "reasoning_effort": "max"}, "hi", 8)
            ["chat_template_kwargs"]["reasoning_effort"],
            "max",
        )
        for rejected in ("banana", "minimal", "", 1, 1.0, -0.01, True, False, float("nan")):
            with self.assertRaisesRegex(ValueError, "reasoning_effort"):
                bench.chat_request_body({"model": "m", "reasoning_effort": rejected}, "hi", 8)
        replaced = bench.chat_request_body({
            "model": "m",
            "reasoning_effort": "off",
            "extra_body": {"chat_template_kwargs": {"reasoning_effort": 0.0}},
        }, "hi", 8)
        self.assertEqual(replaced["chat_template_kwargs"]["reasoning_effort"], 0.0)
        self.assertIsInstance(replaced["chat_template_kwargs"]["reasoning_effort"], float)
        nested_only = bench.chat_request_body({
            "model": "m",
            "chat_template_kwargs": {"reasoning_effort": 0.9},
        }, "hi", 8)
        self.assertEqual(nested_only["chat_template_kwargs"]["reasoning_effort"], 0.9)
        for rejected in ("banana", "minimal", 1.5, False, None):
            with self.assertRaisesRegex(ValueError, "reasoning_effort"):
                bench.chat_request_body({
                    "model": "m",
                    "reasoning_effort": "off",
                    "extra_body": {"chat_template_kwargs": {"reasoning_effort": rejected}},
                }, "hi", 8)
            with self.assertRaisesRegex(ValueError, "reasoning_effort"):
                bench.chat_request_body({
                    "model": "m",
                    "chat_template_kwargs": {"reasoning_effort": rejected},
                }, "hi", 8)
        qwen = bench.chat_request_body({
            "model": "m",
            "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False},
            "mtp_enabled": False,
            "mtp_depth": 1,
        }, "hi", 8)
        self.assertEqual(qwen["chat_template_kwargs"]["reasoning_effort"], "off")
        self.assertIs(qwen["chat_template_kwargs"]["enable_thinking"], False)
        self.assertNotIn("mtp_enabled", qwen)
        self.assertNotIn("mtp_depth", qwen)
        self.assertNotIn("mtp_fixed_depth", qwen)

    def test_mtp_ledger_names_the_setting_and_does_not_apply_it(self):
        unknown = bench._mtp_record({"mtp_enabled": True})
        self.assertEqual(unknown["omlx_knob"], "mtp_fixed_depth")
        self.assertEqual(unknown["omlx_knob_kind"], "setting-name")
        self.assertEqual(unknown["mtp_mode"], "unknown")
        self.assertEqual(unknown["depth_source"], "unset")
        self.assertNotIn("mtp_fixed_depth", unknown)
        self.assertNotIn("admin_put", unknown)
        self.assertNotIn("mtp_depth", unknown)
        labeled = bench._mtp_record({"mtp_enabled": True, "mtp_depth": 1})
        self.assertEqual(labeled["mtp_depth"], 1)
        self.assertEqual(labeled["depth_source"], "config")
        self.assertEqual(labeled["mtp_mode"], "unknown")
        self.assertNotIn("mtp_fixed_depth", labeled)
        self.assertNotIn("admin_put", labeled)
        omitted = bench._mtp_record({"mtp_enabled": False, "mtp_depth": None})
        self.assertIs(omitted["mtp_enabled"], False)
        self.assertEqual(omitted["mtp_mode"], "unknown")
        self.assertEqual(omitted["depth_source"], "unset")
        self.assertNotIn("mtp_fixed_depth", omitted)
        self.assertNotIn("mtp_depth", omitted)
        self.assertIsNone(bench._mtp_record({}))
        self.assertIsNone(bench._mtp_record({"mtp_depth": None}))
        with self.assertRaisesRegex(ValueError, "mtp_depth"):
            bench._mtp_record({"mtp_depth": -1})
        body = bench.chat_request_body({"model": "m", "mtp_enabled": True, "mtp_depth": 2}, "hi", 8)
        self.assertNotIn("mtp_enabled", body)
        self.assertNotIn("mtp_depth", body)
        self.assertNotIn("mtp_fixed_depth", body)

    def test_thinking_truncated_still_fails_at_numeric_zero(self):
        state = State()
        state.measured = [good_spec(
            content="",
            reasoning="still thinking about the lighthouse",
            reasoning_events=4,
            completion_tokens=8,
            finish_reason="length",
            gap_s=0.4,
            content_events=1,
        )]
        server, state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=1, reasoning_effort=0.0)
        self.assertEqual(code, 1, row)
        self.assertFalse(row["ok"])
        self.assertEqual(row["c1_all"], [])
        sample = row["c1_samples"][0]
        self.assertTrue(sample["thinking_truncated"])
        self.assertIn("thinking_truncated", sample["flags"])
        self.assertIsNone(sample["decode"])
        self.assertEqual(row["sampler"]["reasoning_effort"], 0.0)
        chats = [item["body"] for item in state.seen if item["path"] == "/v1/chat/completions"]
        self.assertTrue(chats)
        for body in chats:
            self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], 0.0)
            self.assertNotIn("mtp_fixed_depth", body)

    def test_qwen_examples_record_the_effective_sampler(self):
        examples = os.path.join(ROOT, "skills", "inference-optimisation", "examples")
        for name in ("config-qwen4-omlx.json", "config-qwen4-mlx-vlm.json"):
            with open(os.path.join(examples, name), encoding="utf-8") as handle:
                cfg = json.load(handle)
            body = bench.chat_request_body(cfg, "hi", 16)
            recorded = bench._sampler_from_body(body)
            self.assertIn("chat_template_kwargs", recorded)
            self.assertEqual(recorded["reasoning_effort"], cfg["reasoning_effort"])
            template = cfg.get("chat_template_kwargs") or {}
            if "enable_thinking" in template:
                self.assertIs(recorded["enable_thinking"], template["enable_thinking"])
            self.assertEqual(body["max_tokens"], 16)
            self.assertIs(body["stream"], True)
            self.assertIs(body["stream_options"]["include_usage"], True)
            long_body = bench.chat_request_body(cfg, "hi", 256, temperature=cfg.get("temperature", 0.0))
            self.assertEqual(long_body["temperature"], cfg["temperature"])
            self.assertNotIn("mtp_fixed_depth", body)
            record = bench._mtp_record(cfg)
            self.assertEqual(record["omlx_knob"], "mtp_fixed_depth")
            self.assertEqual(record["omlx_knob_kind"], "setting-name")
            self.assertEqual(record["mtp_mode"], "unknown")
            self.assertNotIn("mtp_fixed_depth", record)
            self.assertNotIn("admin_put", record)
            self.assertNotIn("adaptive", record.values())
            self.assertNotIn("fixed-label", record.values())
            if name == "config-qwen4-omlx.json":
                self.assertIs(record["mtp_enabled"], False)
                self.assertEqual(record["mtp_depth"], 1)
                self.assertEqual(record["depth_source"], "config")
                self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], "off")
            if name == "config-qwen4-mlx-vlm.json":
                self.assertIs(record["mtp_enabled"], False)
                self.assertEqual(record["depth_source"], "unset")
                self.assertNotIn("mtp_depth", record)

    def test_inkling_example_labels_unknown_mtp_and_sends_0_9(self):
        path = os.path.join(
            ROOT, "skills", "inference-optimisation", "examples", "config-inkling-unbound.json")
        with open(path, encoding="utf-8") as handle:
            cfg = json.load(handle)
        self.assertEqual(cfg["reasoning_effort"], 0.9)
        self.assertNotIn("mtp_depth", cfg)
        self.assertIs(cfg["mtp_enabled"], True)
        self.assertNotIn("stop", cfg)
        body = bench.chat_request_body(cfg, "hi", 16)
        self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], 0.9)
        self.assertEqual(body["temperature"], 0.6)
        self.assertEqual(body["top_p"], 1.0)
        self.assertNotIn("mtp_enabled", body)
        self.assertNotIn("mtp_fixed_depth", body)
        record = bench._mtp_record(cfg)
        self.assertEqual(record["omlx_knob"], "mtp_fixed_depth")
        self.assertEqual(record["omlx_knob_kind"], "setting-name")
        self.assertEqual(record["mtp_mode"], "unknown")
        self.assertEqual(record["depth_source"], "unset")
        self.assertNotIn("mtp_fixed_depth", record)
        self.assertNotIn("admin_put", record)
        gotchas = os.path.join(ROOT, "skills", "inference-optimisation", "references", "gotchas.md")
        with open(gotchas, encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn("`none`, `off`, and `0.0` still think", text)
        self.assertIn("stays a correct drop", text)
        self.assertIn("setting name", text)
        self.assertIn("mtp_mode` `unknown`", text)
        self.assertNotIn("mtp_mode` `adaptive`", text)
        self.assertNotIn("fixed-label", text)


if __name__ == "__main__":
    unittest.main()
