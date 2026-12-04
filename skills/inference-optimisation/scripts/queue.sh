#!/usr/bin/env bash
# Serialized GPU queue: runs bench.py on each config in order, one GPU job at a time across all callers.
#   queue.sh ctl-a cand ctl-b            # interleave controls around each candidate
#   BENCH_FLAGS="--long 131072" queue.sh cand
# Detach long queues so they survive agent/terminal restarts (portable; no setsid):
#   nohup bash queue.sh ctl-a cand ctl-b > queue.log 2>&1 < /dev/null & disown
# Run from your experiment directory (the one holding configs/ and ledger.jsonl).
# Each arm writes its own runs-<name>-<utc>-<pid>-<pos>.log, so
# `queue.sh base cand base` does not overwrite the first base log.
# Bash 3.2 (macOS /bin/bash 3.2.57): no associative arrays, mapfile, or readarray.
# Locking: flock(1) when it is on PATH, otherwise an atomic mkdir directory with a
# pid file. A dead holder's lock is taken over. The queue never runs without a lock.
set -euo pipefail

LOCK=${QUEUE_LOCK:-/tmp/inference-hillclimb.lock}
LOCK_DIR="${LOCK}.d"
BENCH=${BENCH:-$(dirname "$0")/bench.py}
LOCK_KIND=""
CHILD=""

release_mkdir_lock() {
  if [ "$LOCK_KIND" = "mkdir" ]; then
    rm -rf "$LOCK_DIR" || true
  fi
}

kill_child() {
  if [ -n "$CHILD" ]; then
    kill "$CHILD" 2>/dev/null || true
    wait "$CHILD" 2>/dev/null || true
    CHILD=""
  fi
}

# Publish our pid only if the file does not already exist (noclobber), then
# confirm the directory still names us. A waiter that removes a stale lock
# between mkdir and the write cannot make two queues both believe they hold it.
hold_mkdir_lock() {
  set -o noclobber
  if echo $$ > "$LOCK_DIR/pid"; then
    set +o noclobber
    owner=""
    IFS= read -r owner < "$LOCK_DIR/pid" || true
    if [ "$owner" = "$$" ]; then
      return 0
    fi
  else
    set +o noclobber
  fi
  return 1
}

pid_is_stale() {
  holder=$1
  case "$holder" in
    ''|*[!0-9]*)
      return 0
      ;;
  esac
  # Our own pid in a lock we do not hold is a recycled pid, not a live holder.
  if [ "$holder" = "$$" ]; then
    return 0
  fi
  if kill -0 "$holder" 2>/dev/null; then
    return 1
  fi
  return 0
}

acquire_lock() {
  if command -v flock >/dev/null 2>&1; then
    exec 9>"$LOCK" || { echo "queue.sh: cannot open lock file $LOCK" >&2; exit 1; }
    if ! flock 9; then
      echo "queue.sh: flock failed on $LOCK" >&2
      exit 1
    fi
    LOCK_KIND=flock
    return 0
  fi

  case "$LOCK_DIR" in
    */*) lock_parent=${LOCK_DIR%/*} ;;
    *) lock_parent="." ;;
  esac
  if [ ! -d "$lock_parent" ]; then
    echo "queue.sh: cannot create lock directory $LOCK_DIR (missing $lock_parent)" >&2
    exit 1
  fi

  while :; do
    if mkdir "$LOCK_DIR" 2>/dev/null; then
      if hold_mkdir_lock; then
        LOCK_KIND=mkdir
        return 0
      fi
      # The directory was replaced before the pid write stuck. Do not run unlocked.
      continue
    fi
    if [ ! -d "$LOCK_DIR" ]; then
      echo "queue.sh: cannot create lock directory $LOCK_DIR" >&2
      exit 1
    fi
    holder=""
    if [ -f "$LOCK_DIR/pid" ]; then
      IFS= read -r holder < "$LOCK_DIR/pid" || true
    fi
    if pid_is_stale "$holder"; then
      # Recheck so a holder that just published a live pid is not removed.
      holder2=""
      if [ -f "$LOCK_DIR/pid" ]; then
        IFS= read -r holder2 < "$LOCK_DIR/pid" || true
      fi
      if [ "$holder2" = "$holder" ] && pid_is_stale "$holder2"; then
        rm -rf "$LOCK_DIR" || true
      fi
      continue
    fi
    sleep 1
  done
}

acquire_lock

# wait is a builtin, so INT/TERM run this trap immediately instead of after bench.py exits.
trap 'release_mkdir_lock' EXIT
trap 'kill_child; exit 130' INT
trap 'kill_child; exit 143' TERM

stamp=$(date -u +%Y%m%dT%H%M%SZ)
pos=0
status=0
for n in "$@"; do
  pos=$((pos + 1))
  logf="runs-${n}-${stamp}-$$-${pos}.log"
  # BENCH_FLAGS is split on purpose (the caller passes a flag string).
  # shellcheck disable=SC2086
  python3 "$BENCH" run "configs/$n.json" ${BENCH_FLAGS:-} >"$logf" 2>&1 &
  CHILD=$!
  rc=0
  wait "$CHILD" || rc=$?
  CHILD=""
  if [ "$rc" -eq 0 ]; then
    summary=$(tail -c 300 "$logf" | tr '\n' ' ' | cut -c1-200 || true)
    echo "passed $n: $logf: $summary"
  else
    echo "failed $n (exit $rc). See $logf" >&2
    status=1
  fi
done
echo "QUEUE_DONE $*"
exit "$status"
