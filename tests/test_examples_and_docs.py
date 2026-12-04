"""Example JSON, ceiling files, the no-stop memory cap, and upstream-sync status.

Python 3.9+ and the standard library only. Run from the repo root:

  python3 -m unittest discover -s tests -p 'test_examples_and_docs.py' -v
"""
import importlib.util
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "skills", "inference-optimisation", "examples")
BENCH_PATH = os.path.join(ROOT, "skills", "inference-optimisation", "scripts", "bench.py")
CEILING_PATH = os.path.join(ROOT, "skills", "inference-optimisation", "scripts", "ceiling.py")
SYNC_PATH = os.path.join(ROOT, "UPSTREAM_SYNC.md")
SKILL_PATH = os.path.join(ROOT, "skills", "inference-optimisation", "SKILL.md")
GOTCHAS_PATH = os.path.join(ROOT, "skills", "inference-optimisation", "references", "gotchas.md")
README_PATH = os.path.join(ROOT, "README.md")
EXISTING = os.path.join(EXAMPLES, "config-existing-server.json")

# Post-Wave-1 status of sybil-solutions/inference-optimisation-skill items 1-36.
# Partially addressed and not addressed rows must name what is still missing.
FULLY = {1, 3, 5, 9, 11, 13, 19, 22, 30, 31, 35, 36}
PARTIAL = {4, 7, 8, 14, 16, 21, 23, 24, 28}
NOT_ADDRESSED = {32}
NOT_APPLICABLE = {2, 6, 10, 12, 15, 17, 18, 20, 25, 26, 27, 29, 33, 34}
# Fork issues filed for the rows that are still open. The value is the issue number
# on the-dixie-flatline/inference-optimisation-skill.
FORK_ISSUE = {
    4: 12,
    7: 9,
    8: 9,
    10: 14,
    12: 14,
    14: 10,
    15: 15,
    16: 15,
    17: 15,
    18: 14,
    20: 15,
    21: 8,
    23: 9,
    24: 8,
    26: 13,
    28: 11,
    32: 7,
    33: 14,
    34: 14,
}
REMAINING = {
    4: ("compare", "soak", "equiv", "--json", "GitHub Actions"),
    7: ("results/apple-m4-pro-inkling-2-mini/", "OLLAMA_NUM_PARALLEL"),
    8: ("results/apple-m4-max-qwen-pi/",),
    14: ("Arabic", "Tatweel"),
    16: ("results/arete-27b-2x-rtx3060/", "router-log-is-not-usage"),
    21: ("preflight.py", "DEAD-ENDS.md", "leaderboard"),
    23: ("results/m2-max-64gb-inkling-2-mini/", "1.074%"),
    24: ("preflight.py", "fcntl", "DEAD-ENDS.md"),
    28: ("finish_reason=stop", "shared GPU lock"),
}
ABSENT = {
    32: ("fanless", "skinny_qmm", "131.6"),
}
MERGE_COMMITS = (
    "672095f4b497b601e631c576556a6f306a6665e4",
    "b90a33e686351177792d73d1116b1cf8e22643c2",
    "4e80da7cbff0319e6ddbf1f40563d9a6f7c2a907",
    "c72d58c48157f01faeacedca17e3bf9a509e4647",
    "b82a0f0a7d88c799b11308d26706270b6b622d12",
)
QUALIFIED_REF = re.compile(
    r"(?:sybil-solutions|the-dixie-flatline)/inference-optimisation-skill#\d+"
)
ITEM_REF = re.compile(r"sybil-solutions/inference-optimisation-skill#(\d+)")
MEASURED = (
    "The quick brown fox jumps over the lazy dog. "
    "Pack my box with five dozen liquor jugs."
)


def _load(path):
    name = "examples_docs_" + os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ceiling = _load(CEILING_PATH)
bench = _load(BENCH_PATH)


def _comment_outside_string(text):
    """True when //, /*, or # appears outside a JSON string."""
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == "#" or text.startswith("//", i) or text.startswith("/*", i):
            return True
        i += 1
    return False


def _table_cells(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


class _ReuseServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _handler():
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path.split("?", 1)[0] != "/v1/models":
                self.send_error(404)
                return
            body = json.dumps({"data": [{"id": "m"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            body = json.loads(raw.decode("utf-8") or "{}")
            # The watchdog's first sample waits out interval_s. Hold the request
            # open so a cap breach lands during the run, not after it returns.
            time.sleep(0.25)
            self._sse(int(body.get("max_tokens") or 0))

        def _sse(self, max_tokens):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if max_tokens >= 512:
                parts = [MEASURED[i:i + 8] for i in range(0, len(MEASURED), 8)]
                usage = {"prompt_tokens": 42, "completion_tokens": 8, "total_tokens": 50}
                gap = 0.04
            else:
                parts = ["ok"]
                usage = {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
                gap = 0
            for index, part in enumerate(parts):
                if index and gap:
                    time.sleep(gap)
                self._event({"choices": [{"index": 0, "delta": {"content": part}}]})
            self._event({
                "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                "usage": usage,
            })
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def _event(self, obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode("utf-8") + b"\n\n")
            self.wfile.flush()

    return Handler


class ExampleAndDocTests(unittest.TestCase):
    def test_every_example_json_parses_and_matches_schema(self):
        paths = sorted(
            os.path.join(EXAMPLES, name)
            for name in os.listdir(EXAMPLES)
            if name.endswith(".json")
        )
        self.assertGreaterEqual(len(paths), 3, paths)
        kinds = set()
        for path in paths:
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            obj = self._load_strict(text, path)
            base = os.path.basename(path)
            if base.startswith("ceiling-"):
                kinds.add("ceiling")
                ceiling.validate(obj)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    ceiling.main(path)
                self.assertIn("Decode ceiling", buf.getvalue(), path)
            elif base.startswith("config-"):
                kinds.add("config")
                self._assert_config_types(obj, path)
            else:
                self.assertIsInstance(obj, (dict, list), path)
        self.assertEqual(kinds, {"ceiling", "config"})

    def test_existing_server_example_has_cap_and_no_stop(self):
        with open(EXISTING, encoding="utf-8") as handle:
            text = handle.read()
        cfg = self._load_strict(text, EXISTING)
        self.assertNotIn("stop", cfg)
        self.assertNotIn("launch", cfg)
        self.assertEqual(cfg["memory"]["cap_gib"], 90)
        self.assertIsInstance(cfg["memory"]["cap_gib"], int)
        self.assertEqual(cfg["memory"]["interval_s"], 3)
        self.assertEqual(
            cfg["memory"]["probe"],
            ["bash", "skills/inference-optimisation/scripts/mem.sh", "omlx-server", "auto"],
        )
        self.assertEqual(cfg["api_key_env"], "OMLX_API_KEY")
        self.assertTrue(cfg["require_ac"])

    def test_cap_breach_without_stop_flags_and_kills_nothing(self):
        row, calls, server, sentinel, _stop, _marker = self._run_existing_shaped(with_stop=False)
        self.assertIn("MEM_CAP", row["flags"])
        self.assertFalse(row["ok"])
        # One byte over cap_gib GiB. The ledger rounds to 90.00, and the flag
        # is what proves the comparison used bytes rather than a whole extra GiB.
        self.assertEqual(row["mem_peak_gib"], 90.0)
        self.assertEqual(len(row["c1_all"]), 1)
        self._assert_process_calls(calls, extra_ok=())
        self._assert_still_alive(server, sentinel)

    def test_cap_gib_plus_one_byte_does_not_trip(self):
        with open(EXISTING, encoding="utf-8") as handle:
            cap = json.load(handle)["memory"]["cap_gib"]
        row, calls, server, sentinel, _stop, _marker = self._run_existing_shaped(
            with_stop=False, probe_bytes=int(cap) + 1, expect_trip=False)
        self.assertTrue(row["ok"])
        self.assertNotIn("MEM_CAP", row.get("flags", []))
        self.assertLess(row.get("mem_peak_gib", 0), 1)
        self._assert_process_calls(calls, extra_ok=())
        self._assert_still_alive(server, sentinel)

    def test_process_call_check_allows_a_skills_path(self):
        probe = ["bash", "skills/inference-optimisation/scripts/mem.sh", "omlx-server", "auto"]
        self._probe = probe
        self._assert_process_calls([probe], extra_ok=())
        with self.assertRaises(AssertionError):
            self._assert_process_calls([["kill", "-TERM", "1"]], extra_ok=())

    def test_cap_breach_with_stop_runs_that_command_only(self):
        row, calls, server, sentinel, stop, marker = self._run_existing_shaped(with_stop=True)
        self.assertIn("MEM_CAP", row["flags"])
        self.assertFalse(row["ok"])
        self.assertEqual(calls.count(stop), 1, calls)
        with open(marker, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "stopped")
        self._assert_process_calls(calls, extra_ok=(stop,))
        self._assert_still_alive(server, sentinel)

    def test_docs_state_cap_breach_does_not_stop_external_server(self):
        phrase = "does not stop the server"
        for path in (SKILL_PATH, GOTCHAS_PATH, README_PATH, SYNC_PATH):
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            self.assertIn("config-existing-server.json", text, path)
            self.assertIn("cap_gib", text, path)
            self.assertIn("MEM_CAP", text, path)
            self.assertIn(phrase, text, path)

    def test_upstream_sync_has_no_stale_wave1_markers(self):
        text = self._sync()
        self.assertIsNone(re.search(r"wave\s*1\s+in\s+progress", text, re.I), text)
        self.assertIsNone(
            re.search(r"scripts?.{0,160}still.{0,80}fda968e", text, re.I | re.S))
        self.assertIsNone(re.search(r"still\s+at\s+[`']?fda968e", text, re.I))
        self.assertIsNone(re.search(r"still\s+upstream\b", text, re.I))
        self.assertNotIn("still the upstream snapshot", text)
        self.assertIn("fda968e", text)
        self.assertIn("b82a0f0a7d88c799b11308d26706270b6b622d12", text)
        self.assertIn("landed through", text)
        self.assertNotIn("`main` is the merge", text)
        self.assertNotIn("bench.py`, and `mem.sh` in this tree are those harness commits", text)
        self.assertIn("708e45e98599c26648edaeebc54c1eb78bfdb821", text)
        self.assertIn("cap-breach docstring", text)
        self.assertNotIn("authentication off", text)
        self.assertIn("allow_unauthenticated_inference", text)
        for sha in MERGE_COMMITS:
            self.assertIn(sha, text, sha)

    def test_upstream_tracking_table_has_no_bare_hashes(self):
        text = self._sync()
        start = text.index("## Issues")
        stripped = QUALIFIED_REF.sub("QUALIFIED", text[start:])
        bare = re.findall(r"#\d+", stripped)
        self.assertEqual(bare, [])
        # The preamble above the tables uses the same qualified form.
        whole = QUALIFIED_REF.sub("QUALIFIED", text)
        self.assertEqual(re.findall(r"#\d+", whole), [])

    def test_every_upstream_item_has_one_post_wave1_status(self):
        self.assertEqual(
            sorted(FULLY | PARTIAL | NOT_ADDRESSED | NOT_APPLICABLE),
            list(range(1, 37)),
        )
        found = {}
        for number, cells in self._upstream_rows():
            self.assertNotIn(number, found, number)
            status = cells[-1]
            found[number] = status
            if number in FULLY:
                self.assertTrue(status.startswith("Fully addressed"), status[:80])
            elif number in PARTIAL:
                self.assertTrue(status.startswith("Partially addressed"), status[:80])
                _, _, remaining = status.partition("Remaining:")
                self.assertNotEqual(remaining, "", status[:80])
                for snippet in REMAINING[number]:
                    self.assertIn(snippet, remaining, (number, snippet))
            elif number in NOT_ADDRESSED:
                self.assertTrue(status.startswith("Not addressed"), status[:80])
                _, _, absent = status.partition("Absent:")
                self.assertNotEqual(absent, "", status[:80])
                for snippet in ABSENT[number]:
                    self.assertIn(snippet, absent, (number, snippet))
            else:
                self.assertTrue(status.startswith("N/A."), status[:80])
            if number in FORK_ISSUE:
                link = "the-dixie-flatline/inference-optimisation-skill#%d" % FORK_ISSUE[number]
                self.assertIn(link, status, number)
                self.assertIn("/issues/%d" % FORK_ISSUE[number], status, number)
        self.assertEqual(sorted(found), list(range(1, 37)))
        for issue in range(7, 16):
            self.assertIn(
                "the-dixie-flatline/inference-optimisation-skill#%d" % issue,
                self._sync(),
            )

    def test_skill_lock_rule_matches_queue(self):
        with open(SKILL_PATH, encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn("sleep 0.01", text)
        self.assertIn("/proc/<pid>/cmdline", text)
        self.assertIn("empty cmdline", text)
        self.assertNotIn("An empty, non-numeric, or recycled pid", text)

    def test_markdown_does_not_say_scripts_are_still_upstream(self):
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = [name for name in dirnames if name != ".git"]
            for name in filenames:
                if not name.endswith(".md"):
                    continue
                path = os.path.join(dirpath, name)
                with open(path, encoding="utf-8") as handle:
                    text = handle.read()
                self.assertIsNone(
                    re.search(r"wave\s*1\s+in\s+progress", text, re.I), path)
                self.assertNotIn("still upstream", text, path)
                self.assertNotIn("still the upstream snapshot", text, path)
                self.assertIsNone(
                    re.search(r"on this branch, still", text, re.I), path)

    def _sync(self):
        with open(SYNC_PATH, encoding="utf-8") as handle:
            return handle.read()

    def _upstream_rows(self):
        rows = []
        for line in self._sync().splitlines():
            if not line.startswith("|"):
                continue
            cells = _table_cells(line)
            if not cells or cells[0].startswith("-"):
                continue
            numbers = [int(n) for n in ITEM_REF.findall(cells[0])]
            if not numbers:
                continue
            self.assertEqual(len(numbers), 1, cells[0])
            rows.append((numbers[0], cells))
        return rows

    def _load_strict(self, text, path):
        self.assertFalse(text.startswith("\ufeff"), path)
        self.assertFalse(_comment_outside_string(text), "%s has a comment" % path)
        try:
            obj, end = json.JSONDecoder().raw_decode(text)
        except json.JSONDecodeError as exc:
            self.fail("%s: %s" % (path, exc))
        trailing = text[end:].strip()
        self.assertEqual(trailing, "", "%s has trailing %r" % (path, trailing[:40]))
        return obj

    def _assert_config_types(self, cfg, path):
        self.assertIsInstance(cfg, dict, path)
        self.assertNotIn("url", cfg, path)  # bench.py reads base_url
        url = cfg.get("base_url")
        self.assertIsInstance(url, str, path)
        parts = urllib.parse.urlsplit(url)
        self.assertIn(parts.scheme, ("http", "https"), path)
        self.assertTrue(parts.hostname, path)
        model = cfg.get("model")
        self.assertIsInstance(model, str, path)
        self.assertTrue(model.strip(), path)
        memory = cfg.get("memory")
        self.assertIsInstance(memory, dict, path)
        cap = memory.get("cap_gib")
        self.assertIsInstance(cap, (int, float), path)
        self.assertNotIsInstance(cap, bool, path)
        self.assertTrue(math.isfinite(cap) and cap > 0, path)
        if "interval_s" in memory:
            interval = memory["interval_s"]
            self.assertIsInstance(interval, (int, float), path)
            self.assertNotIsInstance(interval, bool, path)
            self.assertGreater(interval, 0, path)
        for key in ("probe", "launch", "stop"):
            if key == "probe":
                if key not in memory:
                    continue
                value = memory[key]
            else:
                if key not in cfg:
                    continue
                value = cfg[key]
            self.assertIsInstance(value, list, (path, key))
            self.assertTrue(value, (path, key))
            for part in value:
                self.assertIsInstance(part, str, (path, key))
                self.assertTrue(part, (path, key))

    def _run_existing_shaped(self, with_stop, probe_bytes=None, expect_trip=True):
        # Isolated cwd so ledger.jsonl is not the repo's.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

        with open(EXISTING, encoding="utf-8") as handle:
            cfg = json.load(handle)
        self.assertNotIn("stop", cfg)
        stop = None
        marker = None
        if with_stop:
            marker = os.path.join(tmp.name, "stopped.txt")
            script = os.path.join(tmp.name, "mark_stop.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write("open(%r, 'w', encoding='utf-8').write('stopped')\n" % marker)
            stop = [sys.executable, script]
        server = _ReuseServer(("127.0.0.1", 0), _handler())
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self._close_server, server, thread)
        url = "http://127.0.0.1:%d" % server.server_address[1]

        if probe_bytes is None:
            # One byte above cap_gib * 1024**3. A whole extra GiB would still
            # trip a comparison that forgot the unit conversion.
            probe_bytes = int(cfg["memory"]["cap_gib"] * (1024 ** 3)) + 1
        probe = [sys.executable, "-c", "print(%d)" % int(probe_bytes)]
        cfg["base_url"] = url
        cfg["prefill_lengths"] = []
        cfg["concurrency"] = 1
        cfg["require_ac"] = False
        cfg.pop("api_key_env", None)
        cfg["memory"] = {
            "cap_gib": cfg["memory"]["cap_gib"],
            "probe": probe,
            "interval_s": 0.05,
        }
        if stop is None:
            self.assertNotIn("stop", cfg)
        else:
            cfg["stop"] = list(stop)
        path = os.path.join(tmp.name, "existing.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(cfg, handle)
            handle.write("\n")

        sentinel = subprocess.Popen(["sleep", "120"])
        self.addCleanup(self._kill, sentinel)
        calls = []
        real_run = bench.subprocess.run

        def spy(args, **kwargs):
            calls.append(list(args))
            return real_run(args, **kwargs)

        bench.subprocess.run = spy
        self.addCleanup(self._restore_run, real_run)
        out = io.StringIO()
        err = io.StringIO()
        try:
            with redirect_stdout(out), redirect_stderr(err):
                code = bench.main(["run", path, "--reps", "1", "--skip-cN"])
        except SystemExit as exc:
            self.fail("bench.py exited: %s\n%s" % (exc, err.getvalue()))
        self.assertNotIn("Traceback", out.getvalue())
        self.assertNotIn("Traceback", err.getvalue())
        if expect_trip:
            self.assertEqual(code, 1, out.getvalue())
            self.assertIn("MEMORY CAP EXCEEDED", out.getvalue())
        else:
            self.assertEqual(code, 0, out.getvalue() + err.getvalue())
            self.assertNotIn("MEMORY CAP EXCEEDED", out.getvalue())
        with open(os.path.join(tmp.name, "ledger.jsonl"), encoding="utf-8") as handle:
            row = json.loads(handle.readline())
        self._probe = probe
        time.sleep(0.3)
        return row, list(calls), (url, thread), sentinel, stop, marker

    def _assert_process_calls(self, calls, extra_ok):
        self.assertTrue(calls, "memory probe never ran")
        allowed = {tuple(self._probe)}
        for extra in extra_ok:
            allowed.add(tuple(extra))
        banned = ("kill", "pkill", "killall", "docker")
        for call in calls:
            if call and call[0] == "pmset":
                continue
            self.assertIn(tuple(call), allowed, call)
            for part in call:
                self.assertNotIn(os.path.basename(str(part)), banned, call)

    def _assert_still_alive(self, server, sentinel):
        url, thread = server
        self.assertTrue(thread.is_alive())
        self.assertIsNone(sentinel.poll())
        os.kill(sentinel.pid, 0)
        with urllib.request.urlopen(url + "/v1/models", timeout=2) as response:
            body = json.loads(response.read().decode("utf-8"))
        self.assertTrue(body.get("data"))

    def _close_server(self, server, thread):
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    def _kill(self, proc):
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=2)

    def _restore_run(self, real_run):
        bench.subprocess.run = real_run


if __name__ == "__main__":
    unittest.main()
