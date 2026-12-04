#!/usr/bin/env bash
# queue.sh: bash 3.2 syntax, mkdir lock fallback (no flock), stale-pid takeover,
# distinct logs for a repeated arm name, and non-zero exit when a run fails.
#   bash tests/test_queue_lock.sh
set -u
cd "$(dirname "$0")/.."
Q="$(pwd)/skills/inference-optimisation/scripts/queue.sh"
TMP=$(mktemp -d)
p1=""
p2=""
p4=""
cleanup_test() {
  if [ -n "$p1" ]; then kill "$p1" 2>/dev/null || true; fi
  if [ -n "$p2" ]; then kill "$p2" 2>/dev/null || true; fi
  if [ -n "$p4" ]; then kill "$p4" 2>/dev/null || true; fi
  rm -rf "$TMP"
}
trap cleanup_test EXIT
fail=0

say() { printf '%s\n' "$*"; }

say "1. bash -n, strict mode, and no bash 4+ / setsid"
bash -n "$Q" || { say "FAIL: bash -n $Q"; fail=1; }
grep -q 'set -euo pipefail' "$Q" || { say "FAIL: missing set -euo pipefail"; fail=1; }
grep -q 'nohup ' "$Q" || { say "FAIL: missing portable nohup detach hint"; fail=1; }
# Comments may name the constructs they forbid. Flag only non-comment lines.
if grep -nE 'setsid|declare[[:space:]]+-A|mapfile|readarray' "$Q" | grep -vE '^[0-9]+:[[:space:]]*#'; then
  say "FAIL: Linux-only or bash 4+ construct in queue.sh"
  fail=1
fi

BIN="$TMP/bin"
mkdir -p "$BIN" "$TMP/configs"
# bash itself must be on the restricted PATH: `PATH=... bash` looks bash up in that PATH.
for cmd in bash python3 mkdir rm sleep date tail tr cut cat; do
  src=$(command -v "$cmd") || { say "FAIL: missing $cmd"; exit 1; }
  ln -s "$src" "$BIN/$cmd"
done
if PATH="$BIN" command -v flock >/dev/null 2>&1; then
  say "FAIL: restricted PATH still finds flock"
  exit 1
fi

# Ignore caller-supplied bench knobs so a leftover COUNTER or BENCH_SLEEP cannot
# change this run.
unset COUNTER BENCH_SLEEP
export QUEUE_LOCK="$TMP/queue.lock"
export BENCH="$TMP/bench.py"
export TRACE="$TMP/trace"

for name in one two base cand good bad slow flocka flockb; do
  printf '%s\n' '{}' > "$TMP/configs/$name.json"
done

cat > "$BENCH" <<'PY'
import os, sys, time
if len(sys.argv) < 3:
    sys.stderr.write("bench stub: missing config\n")
    sys.exit(2)
cfg = sys.argv[2]
trace = os.environ.get("TRACE", "")
if trace:
    with open(trace, "a") as fh:
        fh.write("start %s %.6f\n" % (cfg, time.time()))
delay = float(os.environ.get("BENCH_SLEEP", "0") or "0")
if delay:
    time.sleep(delay)
counter = os.environ.get("COUNTER", "")
n = 0
if counter:
    if os.path.exists(counter):
        raw = open(counter).read().strip() or "0"
        n = int(raw)
    n += 1
    with open(counter, "w") as fh:
        fh.write("%s\n" % n)
print("run %s %s" % (n, cfg))
if "bad" in cfg:
    sys.exit(7)
if trace:
    with open(trace, "a") as fh:
        fh.write("end %s %.6f\n" % (cfg, time.time()))
PY

run_q() {
  # $1 is PATH (empty means the caller's PATH). Remaining args are queue arms.
  qpath=$1
  shift
  if [ -n "$qpath" ]; then
    PATH="$qpath" bash "$Q" "$@"
  else
    bash "$Q" "$@"
  fi
}

overlap_ok() {
  python3 - "$TRACE" <<'PY'
import sys
prev_end = 0.0
for line in open(sys.argv[1]):
    parts = line.split()
    if len(parts) < 3:
        sys.exit("FAIL: short trace line: %r" % line)
    ts = float(parts[-1])
    if parts[0] == "start" and ts < prev_end:
        sys.exit("FAIL: two benches overlapped")
    if parts[0] == "end":
        prev_end = ts
PY
}

# Poll every 0.1s. The first argument is the number of attempts, not seconds.
wait_for() {
  ticks=$1
  shift
  i=0
  while [ "$i" -lt "$ticks" ]; do
    if "$@"; then
      return 0
    fi
    i=$((i + 1))
    sleep 0.1
  done
  return 1
}

lock_held() { [ -d "$QUEUE_LOCK.d" ] && [ -f "$QUEUE_LOCK.d/pid" ]; }
lock_free() { [ ! -d "$QUEUE_LOCK.d" ]; }
trace_started() { [ -f "$TRACE" ] && grep -q '^start ' "$TRACE"; }

say "2. mkdir fallback acquires, blocks a second queue, and releases"
: > "$TRACE"
export BENCH_SLEEP=2
(cd "$TMP" && run_q "$BIN" one >"$TMP/q1.log" 2>&1) &
p1=$!
(cd "$TMP" && run_q "$BIN" two >"$TMP/q2.log" 2>&1) &
p2=$!
if ! wait_for 50 lock_held; then
  say "FAIL: mkdir lock was not acquired"
  fail=1
fi
wait "$p1" || { say "FAIL: first queue exited non-zero"; fail=1; }
wait "$p2" || { say "FAIL: second queue exited non-zero"; fail=1; }
p1=""
p2=""
overlap_ok || fail=1
grep -q "QUEUE_DONE" "$TMP/q1.log" || { say "FAIL: first queue did not finish"; fail=1; }
grep -q "QUEUE_DONE" "$TMP/q2.log" || { say "FAIL: second queue did not finish"; fail=1; }
lock_free || { say "FAIL: mkdir lock was not released"; fail=1; }
unset BENCH_SLEEP

say "3. a dead holder's pid lock is taken over"
mkdir -p "$QUEUE_LOCK.d"
printf '%s\n' 99999999 > "$QUEUE_LOCK.d/pid"
(cd "$TMP" && run_q "$BIN" one >"$TMP/q3.log" 2>&1) || { say "FAIL: stale lock wedged the queue"; fail=1; }
grep -q "QUEUE_DONE" "$TMP/q3.log" || { say "FAIL: stale takeover did not finish"; fail=1; }
lock_free || { say "FAIL: stale takeover left the lock behind"; fail=1; }

say "4. SIGINT releases the mkdir lock without waiting for the bench"
# A script backgrounded without job control inherits SIGINT ignored, and bash
# will not trap it. Monitor mode gives this job the default SIGINT disposition
# so the queue's trap can run. exec makes p4 the queue.sh process itself.
export BENCH_SLEEP=30
: > "$TRACE"
set -m
(cd "$TMP" && PATH="$BIN" exec bash "$Q" slow >"$TMP/q4.log" 2>&1) &
p4=$!
set +m
if ! wait_for 50 trace_started; then
  say "FAIL: bench did not start before SIGINT"
  fail=1
else
  kill -INT "$p4" 2>/dev/null || true
  if ! wait_for 50 lock_free; then
    say "FAIL: lock survived SIGINT"
    fail=1
  fi
  if kill -0 "$p4" 2>/dev/null; then
    say "FAIL: queue still running after SIGINT"
    fail=1
    kill -KILL "$p4" 2>/dev/null || true
  fi
fi
wait "$p4" 2>/dev/null || true
p4=""
unset BENCH_SLEEP

say "5. a missing lock parent exits non-zero and does not run the bench"
rm -f "$TMP"/runs-one-*.log
(cd "$TMP" && QUEUE_LOCK="$TMP/missing/queue.lock" run_q "$BIN" one >"$TMP/nolock.out" 2>"$TMP/nolock.err")
nolock_rc=$?
[ "$nolock_rc" -ne 0 ] || { say "FAIL: unlocked queue continued (exit 0)"; fail=1; }
if ls "$TMP"/runs-one-*.log >/dev/null 2>&1; then
  say "FAIL: bench ran without a lock"
  fail=1
fi
export QUEUE_LOCK="$TMP/queue.lock"

say "6. repeated arm names get distinct logs"
export COUNTER="$TMP/counter"
printf '%s\n' 0 > "$COUNTER"
(cd "$TMP" && run_q "$BIN" base cand base >"$TMP/q5.log" 2>&1) || { say "FAIL: distinct-log queue failed"; fail=1; }
unset COUNTER
base_n=0
cand_n=0
base_bodies=""
for f in "$TMP"/runs-base-*.log; do
  if [ -f "$f" ]; then
    base_n=$((base_n + 1))
    body=$(cat "$f")
    case "$base_bodies" in
      *"|$body|"*)
        say "FAIL: two base logs have the same contents ($f)"
        fail=1
        ;;
    esac
    base_bodies="${base_bodies}|${body}|"
    case "$body" in
      *base*) ;;
      *) say "FAIL: base log missing arm name: $f"; fail=1 ;;
    esac
  fi
done
for f in "$TMP"/runs-cand-*.log; do
  [ -f "$f" ] && cand_n=$((cand_n + 1))
done
[ "$base_n" -eq 2 ] || { say "FAIL: expected 2 base logs, got $base_n"; fail=1; }
[ "$cand_n" -eq 1 ] || { say "FAIL: expected 1 cand log, got $cand_n"; fail=1; }
[ ! -e "$TMP/runs-base.log" ] || { say "FAIL: legacy runs-base.log was written"; fail=1; }
grep -q "run 1 " "$TMP"/runs-base-*.log || { say "FAIL: first base log was overwritten"; fail=1; }
grep -q "run 3 " "$TMP"/runs-base-*.log || { say "FAIL: second base log missing"; fail=1; }

say "7. a failed run exits non-zero and later arms still run (mkdir path)"
(cd "$TMP" && run_q "$BIN" good bad good >"$TMP/q6.out" 2>"$TMP/q6.err")
fail_rc=$?
[ "$fail_rc" -ne 0 ] || { say "FAIL: queue exit was 0 after a failed run"; fail=1; }
grep -q "failed bad (exit 7)" "$TMP/q6.err" || { say "FAIL: missing failure line"; fail=1; }
good_n=0
bad_n=0
for f in "$TMP"/runs-good-*.log; do
  [ -f "$f" ] && good_n=$((good_n + 1))
done
for f in "$TMP"/runs-bad-*.log; do
  [ -f "$f" ] && bad_n=$((bad_n + 1))
done
[ "$good_n" -eq 2 ] || { say "FAIL: queue stopped early (good logs=$good_n)"; fail=1; }
[ "$bad_n" -eq 1 ] || { say "FAIL: bad log missing (bad logs=$bad_n)"; fail=1; }

say "8. flock path still locks, logs uniquely, and propagates failure"
if ! command -v flock >/dev/null 2>&1; then
  say "SKIP: flock is not installed; mkdir fallback was already tested"
else
  export QUEUE_LOCK="$TMP/flock.lock"
  rm -f "$QUEUE_LOCK"
  (cd "$TMP" && run_q "" flocka >"$TMP/q7.log" 2>&1) || { say "FAIL: flock queue failed"; fail=1; }
  [ -f "$QUEUE_LOCK" ] || { say "FAIL: flock did not create the lock file"; fail=1; }
  [ ! -d "$QUEUE_LOCK.d" ] || { say "FAIL: flock path also left a mkdir lock"; fail=1; }
  flock_logs=0
  for f in "$TMP"/runs-flocka-*.log; do
    [ -f "$f" ] && flock_logs=$((flock_logs + 1))
  done
  [ "$flock_logs" -eq 1 ] || { say "FAIL: flock path log count $flock_logs"; fail=1; }
  (cd "$TMP" && run_q "" bad >"$TMP/q8.out" 2>"$TMP/q8.err")
  flock_fail=$?
  [ "$flock_fail" -ne 0 ] || { say "FAIL: flock path swallowed a failed run"; fail=1; }
  grep -q "failed bad (exit 7)" "$TMP/q8.err" || { say "FAIL: flock path missing failure line"; fail=1; }
fi

if [ "$fail" -eq 0 ]; then
  say "ALL LOCK TESTS PASSED"
else
  say "LOCK TESTS FAILED"
  exit 1
fi
