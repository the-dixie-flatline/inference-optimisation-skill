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
# Locking always uses an atomic mkdir directory. When flock(1) is on PATH the
# same caller also holds flock on the lock file, so a flock caller and a
# mkdir-only caller exclude each other. A dead holder's directory is claimed
# with rename, never deleted in place. The queue never runs without a lock.
# Upstream: sybil-solutions/inference-optimisation-skill#5, #4, #28, and issue #1.
set -euo pipefail

LOCK=${QUEUE_LOCK:-/tmp/inference-hillclimb.lock}
LOCK_DIR="${LOCK}.d"
BENCH=${BENCH:-$(dirname "$0")/bench.py}
LOCK_KIND=""
CHILD=""
WAIT_ANNOUNCED=""

lock_owner_is_us() {
  local owner
  owner=""
  if [ -f "$LOCK_DIR/pid" ]; then
    IFS= read -r owner < "$LOCK_DIR/pid" || true
  fi
  [ "$owner" = "$$" ]
}

# Live only when this pid is still queue.sh and it is not us.
# ps is read once. An empty line is read again immediately. There is no
# sleep between those two reads: a dead pid's ps is empty on macOS, and a
# delay here would stall every takeover. BSD ps -p does not print a blank
# command for a live process, so two empty reads mean the pid is gone
# unless a cmdline file says otherwise.
# If the second read is still empty:
#   a readable cmdline that contains queue.sh is live (Linux);
#   a readable empty cmdline is not live (zombie, kernel thread);
#   a missing or unreadable cmdline is not live (macOS, or the pid is gone).
# A non-empty command that does not contain queue.sh is stale on the first
# read. cmdline cannot revive it. kill -0 cannot tell "no such process"
# from "not permitted".
# QUEUE_PROC overrides /proc so a test can supply a cmdline file. Unset, it is /proc.
pid_is_stale() {
  local holder cmd proc_root
  holder=$1
  case "$holder" in
    ''|*[!0-9]*)
      return 0
      ;;
  esac
  if [ "$holder" = "$$" ]; then
    return 0
  fi
  proc_root=${QUEUE_PROC:-/proc}
  cmd=$(COLUMNS=512 ps -p "$holder" -o command= 2>/dev/null || true)
  case "$cmd" in
    *queue.sh*)
      return 1
      ;;
  esac
  if [ -n "$cmd" ]; then
    return 0
  fi
  cmd=$(COLUMNS=512 ps -p "$holder" -o command= 2>/dev/null || true)
  case "$cmd" in
    *queue.sh*)
      return 1
      ;;
  esac
  if [ -n "$cmd" ]; then
    return 0
  fi
  if [ -r "$proc_root/$holder/cmdline" ]; then
    cmd=$(tr '\0' ' ' < "$proc_root/$holder/cmdline" 2>/dev/null || true)
    case "$cmd" in
      *queue.sh*)
        return 1
        ;;
    esac
  fi
  return 0
}

terminate_recorded_child() {
  local cpid i
  cpid=$1
  case "$cpid" in
    ''|*[!0-9]*)
      return 0
      ;;
  esac
  if [ "$cpid" = "$$" ]; then
    return 0
  fi
  kill -TERM -"$cpid" 2>/dev/null || kill -TERM "$cpid" 2>/dev/null || true
  i=0
  while [ "$i" -lt 10 ]; do
    if ! COLUMNS=512 ps -p "$cpid" -o pid= >/dev/null 2>&1; then
      return 0
    fi
    i=$((i + 1))
    sleep 0.1
  done
  kill -KILL -"$cpid" 2>/dev/null || kill -KILL "$cpid" 2>/dev/null || true
}

# Signal the bench process group, wait until it is gone, then drop child_pid.
# The lock directory is removed only after this returns.
kill_child() {
  local i
  if [ -n "$CHILD" ]; then
    kill -TERM -"$CHILD" 2>/dev/null || kill -TERM "$CHILD" 2>/dev/null || true
    i=0
    while [ "$i" -lt 10 ]; do
      if ! COLUMNS=512 ps -p "$CHILD" -o pid= >/dev/null 2>&1; then
        break
      fi
      i=$((i + 1))
      sleep 0.1
    done
    if COLUMNS=512 ps -p "$CHILD" -o pid= >/dev/null 2>&1; then
      kill -KILL -"$CHILD" 2>/dev/null || kill -KILL "$CHILD" 2>/dev/null || true
      sleep 0.1
    fi
    wait "$CHILD" 2>/dev/null || true
    CHILD=""
  fi
  if lock_owner_is_us && [ -f "$LOCK_DIR/child_pid" ]; then
    rm -f "$LOCK_DIR/child_pid" || true
  fi
}

# Drop the directory only when it still names us, and only after the child
# process group has exited. A replaced directory belongs to someone else.
release_mkdir_lock() {
  [ "$LOCK_KIND" = "mkdir" ] || return 0
  kill_child
  if lock_owner_is_us; then
    rm -rf "$LOCK_DIR" || true
  fi
  LOCK_KIND=""
}

# Publish our pid only if the file does not already exist (noclobber), then
# confirm the directory still names us. The pid file can be empty for the
# moment between open and write; waiters treat an empty pid as unpublished
# and do not steal the directory in that window.
hold_mkdir_lock() {
  local owner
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

acquire_mkdir_lock() {
  local lock_parent holder child stale_dir claim_warned spins
  case "$LOCK_DIR" in
    */*) lock_parent=${LOCK_DIR%/*} ;;
    *) lock_parent="." ;;
  esac
  if [ ! -d "$lock_parent" ]; then
    echo "queue.sh: cannot create lock directory $LOCK_DIR (missing $lock_parent)" >&2
    exit 1
  fi
  claim_warned=0
  while :; do
    if mkdir "$LOCK_DIR" 2>/dev/null; then
      if hold_mkdir_lock; then
        LOCK_KIND=mkdir
        WAIT_ANNOUNCED=""
        return 0
      fi
      sleep 1
      continue
    fi
    if [ ! -d "$LOCK_DIR" ]; then
      if [ ! -d "$lock_parent" ]; then
        echo "queue.sh: cannot create lock directory $LOCK_DIR" >&2
        exit 1
      fi
      continue
    fi
    holder=""
    if [ -f "$LOCK_DIR/pid" ]; then
      IFS= read -r holder < "$LOCK_DIR/pid" || true
    fi
    if [ -z "$holder" ] && [ -d "$LOCK_DIR" ]; then
      # The creator publishes pid just after mkdir. Stealing in that gap
      # moves a lock that process is about to own, and both then run a bench.
      spins=0
      while [ "$spins" -lt 30 ]; do
        if [ ! -d "$LOCK_DIR" ]; then
          break
        fi
        if [ -f "$LOCK_DIR/pid" ]; then
          IFS= read -r holder < "$LOCK_DIR/pid" || true
          if [ -n "$holder" ]; then
            break
          fi
        fi
        spins=$((spins + 1))
        sleep 0.01
      done
    fi
    if ! pid_is_stale "$holder"; then
      if [ "$WAIT_ANNOUNCED" != "$holder" ]; then
        echo "queue.sh: waiting for lock held by pid $holder" >&2
        WAIT_ANNOUNCED=$holder
      fi
      sleep 1
      continue
    fi
    # Suspected stale. Rename is atomic: one waiter gets the old directory,
    # and a new mkdir of LOCK_DIR cannot be deleted by that waiter.
    stale_dir="$LOCK_DIR.stale.$$"
    if ! mv "$LOCK_DIR" "$stale_dir" 2>/dev/null; then
      if [ "$claim_warned" -eq 0 ]; then
        echo "queue.sh: cannot claim stale lock $LOCK_DIR" >&2
        claim_warned=1
      fi
      sleep 1
      continue
    fi
    claim_warned=0
    holder=""
    if [ -f "$stale_dir/pid" ]; then
      IFS= read -r holder < "$stale_dir/pid" || true
    fi
    if pid_is_stale "$holder"; then
      child=""
      if [ -f "$stale_dir/child_pid" ]; then
        IFS= read -r child < "$stale_dir/child_pid" || true
      fi
      terminate_recorded_child "$child"
      if ! rm -rf "$stale_dir"; then
        echo "queue.sh: cannot remove stale lock $stale_dir" >&2
        sleep 1
      fi
      continue
    fi
    # The pid became a live queue.sh between the check and the rename.
    # Put the directory back when the live path is empty. Never delete it.
    if [ ! -e "$LOCK_DIR" ]; then
      mv "$stale_dir" "$LOCK_DIR" 2>/dev/null || true
    fi
    if [ -d "$stale_dir" ] && [ ! -e "$LOCK_DIR" ]; then
      sleep 1
      mv "$stale_dir" "$LOCK_DIR" 2>/dev/null || true
    fi
    sleep 1
  done
}

acquire_lock() {
  if command -v flock >/dev/null 2>&1; then
    exec 9>"$LOCK" || { echo "queue.sh: cannot open lock file $LOCK" >&2; exit 1; }
    if ! flock 9; then
      echo "queue.sh: flock failed on $LOCK" >&2
      exit 1
    fi
  fi
  acquire_mkdir_lock
}

arm_name_ok() {
  case "$1" in
    ''|*[!A-Za-z0-9._-]*)
      return 1
      ;;
  esac
  return 0
}

run_one_arm() {
  local n logf rc summary
  n=$1
  while :; do
    if ! lock_owner_is_us; then
      LOCK_KIND=""
      acquire_mkdir_lock
      continue
    fi
    pos=$((pos + 1))
    logf="runs-${n}-${stamp}-$$-${pos}.log"
    # set -m: the bench gets its own process group and does not inherit SIGINT ignored.
    # set -f: BENCH_FLAGS still word-splits, but globs such as --note * do not expand.
    # shellcheck disable=SC2086
    set -f
    set -m
    python3 "$BENCH" run "configs/$n.json" ${BENCH_FLAGS:-} </dev/null >"$logf" 2>&1 &
    CHILD=$!
    set +m || true
    set +f || true
    if ! lock_owner_is_us; then
      kill_child
      continue
    fi
    if ! echo "$CHILD" > "$LOCK_DIR/child_pid"; then
      kill_child
      continue
    fi
    rc=0
    wait "$CHILD" || rc=$?
    CHILD=""
    if lock_owner_is_us && [ -f "$LOCK_DIR/child_pid" ]; then
      rm -f "$LOCK_DIR/child_pid" || true
    fi
    if [ "$rc" -eq 0 ]; then
      summary=$(tail -c 300 "$logf" | tr '\n' ' ' | cut -c1-200 || true)
      echo "passed $n: $logf: $summary"
    else
      echo "failed $n (exit $rc). See $logf" >&2
      status=1
    fi
    return 0
  done
}

acquire_lock

# EXIT releases only a directory we still own. INT/TERM/HUP kill the bench
# group first; exit then runs the EXIT trap. Ignored signals cannot be trapped.
trap 'release_mkdir_lock' EXIT || true
trap 'kill_child; exit 130' INT || true
trap 'kill_child; exit 143' TERM || true
trap 'kill_child; exit 129' HUP || true

stamp=$(date -u +%Y%m%dT%H%M%SZ)
pos=0
status=0
for n in "$@"; do
  if ! arm_name_ok "$n"; then
    echo "queue.sh: rejecting arm name: $n" >&2
    status=1
    continue
  fi
  run_one_arm "$n"
done
if [ "$status" -eq 0 ]; then
  echo "QUEUE_DONE $*"
else
  echo "QUEUE_FAILED $*" >&2
fi
exit "$status"
