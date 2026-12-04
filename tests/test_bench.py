"""Stdlib tests for the oMLX bench harness. Python 3.9+."""
import importlib.util
import io
import json
import os
import socket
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
            if self.path.split("?", 1)[0] == "/v1/models":
                self._json(200, {"data": [{"id": "m", "max_model_len": 8192}]})
                return
            self._json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            body = json.loads(raw.decode("utf-8") or "{}") if raw else {}
            self._record(body)
            path = self.path.split("?", 1)[0]
            if path in ("/tokenize", "/v1/tokenize"):
                if state.tokenize == "missing":
                    self._json(404, {"error": "no tokenizer"})
                    return
                text = _prompt_text(body)
                count = max(1, len(text) // 4)
                self._json(200, {"count": count, "tokens": [1] * min(count, 8), "max_model_len": 8192})
                return
            if path == "/v1/chat/completions":
                self._sse(_spec_for(state, body))
                return
            self._json(404, {"error": "not found"})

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
            if gap:
                emit({"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]})
                time.sleep(gap)
                second = {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}
                if usage is not None:
                    second["usage"] = usage
                emit(second)
            else:
                event = {"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": reason}]}
                if usage is not None:
                    event["usage"] = usage
                emit(event)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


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

    def test_coalesced_bang_excluded_from_median(self):
        state = State()
        state.measured = [good_spec(cached=15), bang_spec()]
        server, state = self.serve(state)
        code, row, _out, _path = self.run_bench(server.url, reps=2)
        self.assertEqual(code, 0, row)
        self.assertTrue(row["ok"])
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
        self.assertEqual(code, 0, row)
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
        code, row, _out, _path = self.run_bench(server.url, reps=1, prefill_lengths=[64])
        self.assertEqual(code, 0, row)
        self.assertEqual(row["prefill_64_tokens"], 111)
        self.assertEqual(row["prefill_64_size_source"], "tokenize")
        self.assertEqual(row["prefill_64_cached_tokens"], 9)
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


if __name__ == "__main__":
    unittest.main()
