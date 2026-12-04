#!/usr/bin/env bash
# queue.sh: bash 3.2 syntax, mkdir lock, stale-pid takeover, signals, distinct
# logs, and non-zero exit when a run fails.
#   bash tests/test_queue_lock.sh
set -u
cd "$(dirname "$0")/.."
Q="$(pwd)/skills/inference-optimisation/scripts/queue.sh"
TMP=$(mktemp -d)
: > "$TMP/bg.pids"
cleanup_test() {
  if [ -f "$TMP/bg.pids" ]; then
    while IFS= read -r bg; do
      if [ -n "$bg" ]; then
        kill "$bg" 2>/dev/null || true
      fi
    done < "$TMP/bg.pids"
  fi
  rm -rf "$TMP"
}
trap cleanup_test EXIT
fail=0

say() { printf '%s\n' "$*"; }
bg_add() { printf '%s\n' "$1" >> "$TMP/bg.pids"; }

say "1. bash -n, strict mode, and no bash 4+ / setsid"
bash -n "$Q" || { say "FAIL: bash -n $Q"; fail=1; }
grep -q 'set -euo pipefail' "$Q" || { say "FAIL: missing set -euo pipefail"; fail=1; }
grep -q 'nohup ' "$Q" || { say "FAIL: missing portable nohup detach hint"; fail=1; }
# Comments may name the constructs they forbid. Flag only non-comment lines.
if grep -nE 'setsid|declare[[:space:]]+-A|mapfile|readarray|wait -n' "$Q" | grep -vE '^[0-9]+:[[:space:]]*#'; then
  say "FAIL: Linux-only or bash 4+ construct in queue.sh"
  fail=1
fi
if grep -nF '|&' "$Q" | grep -vE '^[0-9]+:[[:space:]]*#'; then
  say "FAIL: bash 4 pipe-ampersand in queue.sh"
  fail=1
fi

BIN="$TMP/bin"
mkdir -p "$BIN" "$TMP/configs"
# bash itself must be on the restricted PATH: `PATH=... bash` looks bash up in that PATH.
for cmd in bash python3 mkdir rm mv sleep date tail tr cut cat ps; do
  src=$(command -v "$cmd") || { say "FAIL: missing $cmd"; exit 1; }
  ln -s "$src" "$BIN/$cmd"
done
if PATH="$BIN" command -v flock >/dev/null 2>&1; then
  say "FAIL: restricted PATH still finds flock"
  exit 1
fi

# Ignore caller-supplied bench knobs so a leftover COUNTER or BENCH_SLEEP cannot
# change this run.
unset COUNTER BENCH_SLEEP BENCH_FLAGS ARGV_OUT SPAWN_CHILD GRAND_PID ACTIVE OVERLAPS
export QUEUE_LOCK="$TMP/queue.lock"
export BENCH="$TMP/bench.py"
export TRACE="$TMP/trace"

for name in one two base cand good bad slow flocka flockb note; do
  printf '%s\n' '{}' > "$TMP/configs/$name.json"
done

cat > "$BENCH" <<'PY'
import os, sys, time, subprocess
if len(sys.argv) < 3:
    sys.stderr.write("bench stub: missing config\n")
    sys.exit(2)
cfg = sys.argv[2]
argv_out = os.environ.get("ARGV_OUT", "")
if argv_out:
    with open(argv_out, "w") as fh:
        fh.write("\n".join(sys.argv) + "\n")
trace = os.environ.get("TRACE", "")
if trace:
    import fcntl
    with open(trace, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write("start %s %.6f\n" % (cfg, time.time()))
        fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)
if os.environ.get("SPAWN_CHILD"):
    proc = subprocess.Popen(["sleep", "60"])
    gpath = os.environ.get("GRAND_PID", "")
    if gpath:
        with open(gpath, "w") as fh:
            fh.write("%s\n" % proc.pid)
            fh.flush()
            os.fsync(fh.fileno())
delay = float(os.environ.get("BENCH_SLEEP", "0") or "0")

def adjust(delta):
    path = os.environ.get("ACTIVE", "")
    if not path:
        return
    import fcntl
    with open(path, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        raw = fh.read().strip() or "0"
        cur = int(raw) + delta
        if delta > 0 and cur > 1:
            ov = os.environ.get("OVERLAPS", "")
            if ov:
                with open(ov, "a") as oh:
                    oh.write("overlap %s\n" % cur)
                    oh.flush()
        if cur < 0:
            cur = 0
        fh.seek(0)
        fh.truncate()
        fh.write("%s\n" % cur)
        fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)

adjust(1)
try:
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
        import fcntl
        with open(trace, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            fh.write("end %s %.6f\n" % (cfg, time.time()))
            fh.flush()
            fcntl.flock(fh, fcntl.LOCK_UN)
finally:
    adjust(-1)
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

# In-flight count is taken under fcntl.flock inside the bench. A start/start/end/end
# trace is an overlap even when each start is earlier than the previous end only
# after a sort, which the old line-order checker missed.
reset_active() {
  export ACTIVE="$TMP/active"
  export OVERLAPS="$TMP/overlaps"
  printf '0\n' > "$ACTIVE"
  : > "$OVERLAPS"
}
assert_no_overlap() {
  if [ -s "$OVERLAPS" ]; then
    say "FAIL: benches overlapped"
    cat "$OVERLAPS" >&2
    fail=1
    return 1
  fi
  return 0
}
clear_active() {
  unset ACTIVE OVERLAPS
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

# Reap pid, or return 124 if it is still alive after secs seconds.
deadline_wait() {
  secs=$1
  pid=$2
  i=0
  max=$((secs * 10))
  while [ "$i" -lt "$max" ]; do
    if ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null || return $?
      return 0
    fi
    i=$((i + 1))
    sleep 0.1
  done
  return 124
}

lock_held() { [ -d "$QUEUE_LOCK.d" ] && [ -f "$QUEUE_LOCK.d/pid" ]; }
lock_free() { [ ! -d "$QUEUE_LOCK.d" ]; }
trace_started() { [ -f "$TRACE" ] && grep -q '^start ' "$TRACE"; }
child_pid_ready() { [ -s "$QUEUE_LOCK.d/child_pid" ]; }
grand_ready() { [ -s "${GRAND_PID:-}" ]; }

say "2. mkdir fallback acquires, blocks a second queue, and releases"
reset_active
: > "$TRACE"
export BENCH_SLEEP=2
(cd "$TMP" && run_q "$BIN" one >"$TMP/q1.log" 2>&1) &
p1=$!
bg_add "$p1"
(cd "$TMP" && run_q "$BIN" two >"$TMP/q2.log" 2>&1) &
p2=$!
bg_add "$p2"
if ! wait_for 50 lock_held; then
  say "FAIL: mkdir lock was not acquired"
  fail=1
fi
wait "$p1" || { say "FAIL: first queue exited non-zero"; fail=1; }
wait "$p2" || { say "FAIL: second queue exited non-zero"; fail=1; }
assert_no_overlap || true
grep -q "QUEUE_DONE" "$TMP/q1.log" || { say "FAIL: first queue did not finish"; fail=1; }
grep -q "QUEUE_DONE" "$TMP/q2.log" || { say "FAIL: second queue did not finish"; fail=1; }
if grep -q "QUEUE_FAILED" "$TMP/q1.log" "$TMP/q2.log"; then
  say "FAIL: successful queue printed QUEUE_FAILED"
  fail=1
fi
lock_free || { say "FAIL: mkdir lock was not released"; fail=1; }
active_left=$(cat "$ACTIVE" 2>/dev/null || echo missing)
[ "$active_left" = "0" ] || { say "FAIL: active count leaked ($active_left)"; fail=1; }
unset BENCH_SLEEP
clear_active

say "3. a dead holder's pid lock is taken over"
mkdir -p "$QUEUE_LOCK.d"
printf '%s\n' 99999999 > "$QUEUE_LOCK.d/pid"
(cd "$TMP" && run_q "$BIN" one >"$TMP/q3.log" 2>&1) || { say "FAIL: stale lock wedged the queue"; fail=1; }
grep -q "QUEUE_DONE" "$TMP/q3.log" || { say "FAIL: stale takeover did not finish"; fail=1; }
lock_free || { say "FAIL: stale takeover left the lock behind"; fail=1; }
if ls "$QUEUE_LOCK".d.stale.* >/dev/null 2>&1; then
  say "FAIL: stale takeover left a renamed lock behind"
  fail=1
fi

say "4. 22-way stale-pid takeover does not overlap"
reset_active
export BENCH_SLEEP=0.2
mkdir -p "$QUEUE_LOCK.d"
printf '%s\n' 99999999 > "$QUEUE_LOCK.d/pid"
stampede_i=0
while [ "$stampede_i" -lt 22 ]; do
  stampede_i=$((stampede_i + 1))
  (cd "$TMP" && run_q "$BIN" one >"$TMP/stampede-$stampede_i.log" 2>&1) &
  bg_add "$!"
  printf '%s\n' "$!" >> "$TMP/stampede.pids"
done
stampede_rc=0
while IFS= read -r sp; do
  if ! deadline_wait 60 "$sp"; then
    say "FAIL: stampede pid $sp did not finish (or failed)"
    stampede_rc=1
    kill "$sp" 2>/dev/null || true
  fi
done < "$TMP/stampede.pids"
[ "$stampede_rc" -eq 0 ] || fail=1
assert_no_overlap || true
stampede_i=0
while [ "$stampede_i" -lt 22 ]; do
  stampede_i=$((stampede_i + 1))
  grep -q "QUEUE_DONE" "$TMP/stampede-$stampede_i.log" || {
    say "FAIL: stampede worker $stampede_i did not print QUEUE_DONE"
    fail=1
  }
done
lock_free || { say "FAIL: stampede left the lock behind"; fail=1; }
unset BENCH_SLEEP
clear_active

say "5. EXIT trap does not delete another holder's lock directory"
export BENCH_SLEEP=30
: > "$TRACE"
set -m
(cd "$TMP" && PATH="$BIN" exec bash "$Q" slow >"$TMP/q-exit.log" 2>&1) &
p_exit=$!
bg_add "$p_exit"
set +m
if ! wait_for 50 trace_started; then
  say "FAIL: holder did not start before lock replace"
  fail=1
else
  rm -rf "$QUEUE_LOCK.d"
  mkdir -p "$QUEUE_LOCK.d"
  printf '%s\n' 99999999 > "$QUEUE_LOCK.d/pid"
  printf 'keep\n' > "$QUEUE_LOCK.d/KEEP"
  kill -TERM "$p_exit" 2>/dev/null || true
  deadline_wait 10 "$p_exit" || true
  if [ ! -d "$QUEUE_LOCK.d" ] || [ ! -f "$QUEUE_LOCK.d/KEEP" ]; then
    say "FAIL: exiting holder deleted the replacement lock"
    fail=1
  fi
fi
rm -rf "$QUEUE_LOCK.d" "$QUEUE_LOCK".d.stale.* 2>/dev/null || true
unset BENCH_SLEEP

say "6. SIGINT kills the bench and its grandchild before releasing the lock"
export BENCH_SLEEP=30
export SPAWN_CHILD=1
export GRAND_PID="$TMP/grand.pid"
rm -f "$GRAND_PID"
: > "$TRACE"
set -m
(cd "$TMP" && PATH="$BIN" exec bash "$Q" slow >"$TMP/q4.log" 2>&1) &
p4=$!
bg_add "$p4"
set +m
if ! wait_for 50 grand_ready; then
  say "FAIL: grandchild did not start before SIGINT"
  fail=1
else
  gpid=$(cat "$GRAND_PID")
  if ! wait_for 50 child_pid_ready; then
    say "FAIL: child_pid was not recorded"
    fail=1
  else
    cpid=$(cat "$QUEUE_LOCK.d/child_pid")
    kill -INT "$p4" 2>/dev/null || true
    if ! wait_for 80 lock_free; then
      say "FAIL: lock survived SIGINT"
      fail=1
    fi
    if COLUMNS=512 ps -p "$gpid" -o pid= >/dev/null 2>&1; then
      say "FAIL: grandchild still alive after SIGINT"
      fail=1
      kill -KILL "$gpid" 2>/dev/null || true
    fi
    if COLUMNS=512 ps -p "$cpid" -o pid= >/dev/null 2>&1; then
      say "FAIL: bench still alive after SIGINT"
      fail=1
      kill -KILL "$cpid" 2>/dev/null || true
    fi
    if kill -0 "$p4" 2>/dev/null; then
      say "FAIL: queue still running after SIGINT"
      fail=1
      kill -KILL "$p4" 2>/dev/null || true
    fi
  fi
fi
deadline_wait 5 "$p4" || true
unset BENCH_SLEEP SPAWN_CHILD GRAND_PID

say "7. SIGHUP kills the child before releasing the lock"
export BENCH_SLEEP=30
: > "$TRACE"
set -m
(cd "$TMP" && PATH="$BIN" exec bash "$Q" slow >"$TMP/q-hup.log" 2>&1) &
p_hup=$!
bg_add "$p_hup"
set +m
if ! wait_for 50 child_pid_ready; then
  say "FAIL: child_pid missing before SIGHUP"
  fail=1
else
  cpid=$(cat "$QUEUE_LOCK.d/child_pid")
  kill -HUP "$p_hup" 2>/dev/null || true
  if ! wait_for 80 lock_free; then
    say "FAIL: lock survived SIGHUP"
    fail=1
  fi
  if COLUMNS=512 ps -p "$cpid" -o pid= >/dev/null 2>&1; then
    say "FAIL: bench still alive after SIGHUP"
    fail=1
    kill -KILL "$cpid" 2>/dev/null || true
  fi
  if kill -0 "$p_hup" 2>/dev/null; then
    say "FAIL: queue still running after SIGHUP"
    fail=1
    kill -KILL "$p_hup" 2>/dev/null || true
  fi
fi
deadline_wait 5 "$p_hup" || true
unset BENCH_SLEEP

say "8. a missing lock parent exits non-zero and does not run the bench"
rm -f "$TMP"/runs-one-*.log
(cd "$TMP" && QUEUE_LOCK="$TMP/missing/queue.lock" run_q "$BIN" one >"$TMP/nolock.out" 2>"$TMP/nolock.err")
nolock_rc=$?
[ "$nolock_rc" -ne 0 ] || { say "FAIL: unlocked queue continued (exit 0)"; fail=1; }
if ls "$TMP"/runs-one-*.log >/dev/null 2>&1; then
  say "FAIL: bench ran without a lock"
  fail=1
fi
export QUEUE_LOCK="$TMP/queue.lock"

say "9. repeated arm names get distinct logs"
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

say "10. a failed run exits non-zero, prints QUEUE_FAILED, and still runs later arms"
(cd "$TMP" && run_q "$BIN" good bad good >"$TMP/q6.out" 2>"$TMP/q6.err")
fail_rc=$?
[ "$fail_rc" -ne 0 ] || { say "FAIL: queue exit was 0 after a failed run"; fail=1; }
grep -q "failed bad (exit 7)" "$TMP/q6.err" || { say "FAIL: missing failure line"; fail=1; }
grep -q "QUEUE_FAILED" "$TMP/q6.err" || { say "FAIL: missing QUEUE_FAILED"; fail=1; }
if grep -q "QUEUE_DONE" "$TMP/q6.out" "$TMP/q6.err"; then
  say "FAIL: failed queue printed QUEUE_DONE"
  fail=1
fi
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

say "11. flock path also holds the mkdir lock and propagates failure"
if ! command -v flock >/dev/null 2>&1; then
  say "SKIP: flock is not installed"
else
  export QUEUE_LOCK="$TMP/flock.lock"
  rm -rf "$QUEUE_LOCK" "$QUEUE_LOCK.d"
  (cd "$TMP" && run_q "" flocka >"$TMP/q7.log" 2>&1) || { say "FAIL: flock queue failed"; fail=1; }
  [ -f "$QUEUE_LOCK" ] || { say "FAIL: flock did not create the lock file"; fail=1; }
  [ ! -d "$QUEUE_LOCK.d" ] || { say "FAIL: flock path left the mkdir lock behind"; fail=1; }
  flock_logs=0
  for f in "$TMP"/runs-flocka-*.log; do
    [ -f "$f" ] && flock_logs=$((flock_logs + 1))
  done
  [ "$flock_logs" -eq 1 ] || { say "FAIL: flock path log count $flock_logs"; fail=1; }
  (cd "$TMP" && run_q "" bad >"$TMP/q8.out" 2>"$TMP/q8.err")
  flock_fail=$?
  [ "$flock_fail" -ne 0 ] || { say "FAIL: flock path swallowed a failed run"; fail=1; }
  grep -q "failed bad (exit 7)" "$TMP/q8.err" || { say "FAIL: flock path missing failure line"; fail=1; }
  grep -q "QUEUE_FAILED" "$TMP/q8.err" || { say "FAIL: flock path missing QUEUE_FAILED"; fail=1; }
  if grep -q "QUEUE_DONE" "$TMP/q8.out" "$TMP/q8.err"; then
    say "FAIL: flock path printed QUEUE_DONE for a failure"
    fail=1
  fi
fi
export QUEUE_LOCK="$TMP/queue.lock"

say "12. flock PATH and mkdir-only PATH exclude each other"
if ! command -v flock >/dev/null 2>&1; then
  say "SKIP: flock is not installed"
else
  reset_active
  export BENCH_SLEEP=0.8
  export QUEUE_LOCK="$TMP/mix.lock"
  rm -rf "$QUEUE_LOCK" "$QUEUE_LOCK.d"
  (cd "$TMP" && run_q "$BIN" one >"$TMP/mix-mkdir.log" 2>&1) &
  p_mix1=$!
  bg_add "$p_mix1"
  (cd "$TMP" && run_q "" two >"$TMP/mix-flock.log" 2>&1) &
  p_mix2=$!
  bg_add "$p_mix2"
  deadline_wait 20 "$p_mix1" || { say "FAIL: mkdir-only queue did not finish"; fail=1; }
  deadline_wait 20 "$p_mix2" || { say "FAIL: flock queue did not finish"; fail=1; }
  assert_no_overlap || true
  grep -q "QUEUE_DONE" "$TMP/mix-mkdir.log" || { say "FAIL: mkdir-only queue failed"; fail=1; }
  grep -q "QUEUE_DONE" "$TMP/mix-flock.log" || { say "FAIL: flock queue failed in the mixed test"; fail=1; }
  [ ! -d "$QUEUE_LOCK.d" ] || { say "FAIL: mixed lock directory left behind"; fail=1; }
  unset BENCH_SLEEP
  clear_active
fi
export QUEUE_LOCK="$TMP/queue.lock"

say "13. an unrelated live pid is not treated as the lock holder"
sleep 30 >/dev/null 2>&1 &
sleep_pid=$!
bg_add "$sleep_pid"
mkdir -p "$QUEUE_LOCK.d"
printf '%s\n' "$sleep_pid" > "$QUEUE_LOCK.d/pid"
(cd "$TMP" && run_q "$BIN" one >"$TMP/q-sleep.log" 2>&1) &
p_sleepq=$!
bg_add "$p_sleepq"
if ! deadline_wait 8 "$p_sleepq"; then
  say "FAIL: unrelated live pid wedged the queue"
  fail=1
  kill "$p_sleepq" 2>/dev/null || true
fi
grep -q "QUEUE_DONE" "$TMP/q-sleep.log" || { say "FAIL: takeover of unrelated pid did not finish"; fail=1; }
if ! kill -0 "$sleep_pid" 2>/dev/null; then
  say "FAIL: takeover killed the unrelated sleep"
  fail=1
fi
kill "$sleep_pid" 2>/dev/null || true
lock_free || { say "FAIL: unrelated-pid takeover left the lock"; fail=1; }

say "14. BENCH_FLAGS globs are not expanded"
printf 'marker\n' > "$TMP/ZZZ_MARKER"
export BENCH_FLAGS='--note *'
export ARGV_OUT="$TMP/argv.txt"
rm -f "$ARGV_OUT"
(cd "$TMP" && run_q "$BIN" note >"$TMP/q-glob.log" 2>&1) || { say "FAIL: glob queue failed"; fail=1; }
grep -qx -- '\*' "$ARGV_OUT" || { say "FAIL: star was not passed literally"; fail=1; }
if grep -q 'ZZZ_MARKER' "$ARGV_OUT"; then
  say "FAIL: BENCH_FLAGS glob expanded"
  fail=1
fi
grep -q "QUEUE_DONE" "$TMP/q-glob.log" || { say "FAIL: glob queue did not finish"; fail=1; }
unset BENCH_FLAGS ARGV_OUT

say "15. an arm name containing ../ is rejected and does not escape the directory"
parent=$(dirname "$TMP")
rm -f "$parent"/PWNED* "$parent"/runs-*PWNED* 2>/dev/null || true
(cd "$TMP" && run_q "$BIN" '../PWNED' >"$TMP/q-name.out" 2>"$TMP/q-name.err")
name_rc=$?
[ "$name_rc" -ne 0 ] || { say "FAIL: traversal arm exited 0"; fail=1; }
grep -q "rejecting arm name" "$TMP/q-name.err" || { say "FAIL: missing rejection"; fail=1; }
grep -q "QUEUE_FAILED" "$TMP/q-name.err" || { say "FAIL: rejected arm did not print QUEUE_FAILED"; fail=1; }
if grep -q "QUEUE_DONE" "$TMP/q-name.out" "$TMP/q-name.err"; then
  say "FAIL: rejected arm printed QUEUE_DONE"
  fail=1
fi
if ls "$parent"/PWNED* >/dev/null 2>&1 || ls "$TMP"/runs-*PWNED* >/dev/null 2>&1; then
  say "FAIL: rejected arm wrote a log"
  fail=1
fi
# A slash anywhere in the name is the traversal, including a deeper relative path.
(cd "$TMP" && run_q "$BIN" 'x/../../../PWNED2' >"$TMP/q-name2.out" 2>"$TMP/q-name2.err")
name2_rc=$?
[ "$name2_rc" -ne 0 ] || { say "FAIL: nested traversal arm exited 0"; fail=1; }
if ls "$parent"/PWNED2* >/dev/null 2>&1; then
  say "FAIL: nested traversal wrote outside the experiment directory"
  fail=1
fi

if [ "$fail" -eq 0 ]; then
  say "ALL LOCK TESTS PASSED"
else
  say "LOCK TESTS FAILED"
  exit 1
fi
