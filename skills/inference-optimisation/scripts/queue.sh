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
# mkdir-only caller exclude each other. A dead holder's directory is renamed
# aside, never deleted in place, and only while this process holds the
# sibling reclaim directory. The pid is published by rename so a waiter never
# sees an empty pid file. Directory swaps use rename(2) with a no-replace
# flag, so an existing destination is left alone. That includes an empty
# directory, which a plain rename(2) would replace. The queue never runs
# without a lock.
# Upstream: sybil-solutions/inference-optimisation-skill#5, #4, #28, and issue #1.
set -euo pipefail

LOCK=${QUEUE_LOCK:-/tmp/inference-hillclimb.lock}
LOCK_DIR="${LOCK}.d"
RECLAIM_DIR="${LOCK_DIR}.reclaim"
BENCH=${BENCH:-$(dirname "$0")/bench.py}
LOCK_KIND=""
CHILD=""
WAIT_ANNOUNCED=""
RECLAIM_HELD=""
STALE_ATTEMPT=0
STALE_NOTES="${LOCK}.stale-notes.$$"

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

read_holder() {
  local owner
  owner=""
  if [ -f "$1" ]; then
    IFS= read -r owner < "$1" || true
  fi
  printf '%s\n' "$owner"
}

# Publish pid by rename. Readers see no pid file, or a file that already
# contains the pid. They never see the empty file noclobber leaves between
# open and write.
publish_pid_file() {
  local dir tmp owner
  dir=$1
  tmp="$dir/pid.$$"
  if ! echo $$ > "$tmp"; then
    rm -f "$tmp" 2>/dev/null || true
    return 1
  fi
  if ! mv "$tmp" "$dir/pid" 2>/dev/null; then
    rm -f "$tmp" 2>/dev/null || true
    return 1
  fi
  owner=""
  IFS= read -r owner < "$dir/pid" || true
  [ "$owner" = "$$" ]
}

reclaim_owner_is_us() {
  local owner
  owner=$(read_holder "$RECLAIM_DIR/pid")
  [ "$owner" = "$$" ]
}

release_reclaim() {
  if reclaim_owner_is_us; then
    rm -rf "$RECLAIM_DIR" || true
  fi
  RECLAIM_HELD=""
}

# Move a directory only when the destination name is absent. mv(1) nests the
# source inside an existing directory. Plain rename(2) replaces an empty
# directory. Linux renameat2(RENAME_NOREPLACE) and macOS renamex_np(RENAME_EXCL)
# fail with EEXIST in both cases.
rename_exclusive() {
  python3 -c '
# queue-rename-exclusive
import ctypes
import errno
import os
import sys

src = sys.argv[1]
dst = sys.argv[2]

def finish(err):
    if err not in (errno.EEXIST, errno.ENOENT, errno.ENOTEMPTY, errno.ENOTDIR):
        sys.stderr.write("queue.sh: rename failed: %s\n" % os.strerror(err))
    sys.exit(1)

if not os.path.isdir(src) or os.path.islink(src):
    finish(errno.ENOTDIR)

plat = sys.platform
if plat.startswith("linux"):
    libname = "libc.so.6"
    syscall = "renameat2"
elif plat == "darwin":
    libname = "/usr/lib/libSystem.B.dylib"
    syscall = "renamex_np"
else:
    finish(errno.ENOSYS)

try:
    libc = ctypes.CDLL(libname, use_errno=True)
    fn = getattr(libc, syscall)
except (OSError, AttributeError):
    finish(errno.ENOSYS)

if syscall == "renameat2":
    fn.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint
    ]
    fn.restype = ctypes.c_int
    rc = fn(-100, os.fsencode(src), -100, os.fsencode(dst), 1)
else:
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    fn.restype = ctypes.c_int
    rc = fn(os.fsencode(src), os.fsencode(dst), 4)

if rc != 0:
    finish(ctypes.get_errno())
' "$1" "$2"
}

note_stale() {
  printf '%s\n%s\n' "$1" "$2" >> "$STALE_NOTES"
}

drop_stale_note() {
  local aside canon keep
  [ -f "$STALE_NOTES" ] || return 0
  keep="$STALE_NOTES.drop"
  : > "$keep"
  while IFS= read -r aside; do
    IFS= read -r canon || canon=""
    if [ "$aside" = "$1" ]; then
      continue
    fi
    printf '%s\n%s\n' "$aside" "$canon" >> "$keep"
  done < "$STALE_NOTES"
  mv "$keep" "$STALE_NOTES" || true
}

# $1 is a directory this process renamed aside. A live queue.sh is put back
# onto $2. It is never deleted, and this function does not return while that
# directory still exists. A stale pid is removed.
restore_or_drop() {
  local aside canon holder
  aside=$1
  canon=$2
  while [ -d "$aside" ]; do
    holder=$(read_holder "$aside/pid")
    if [ "$holder" = "$$" ] || { [ -n "$holder" ] && ! pid_is_stale "$holder"; }; then
      if rename_exclusive "$aside" "$canon"; then
        drop_stale_note "$aside"
        return 0
      fi
      sleep 0.2
      continue
    fi
    rm -rf "$aside" || true
    drop_stale_note "$aside"
    return 0
  done
  drop_stale_note "$aside"
  return 0
}

# Scratch directories are <dir>.stale.<pid>.<attempt>. Exit removes the ones
# this process still has noted, except a live queue.sh, which is put back when
# its canonical name is free and otherwise left under that unique name.
cleanup_stale_dirs() {
  local aside canon holder
  [ -f "$STALE_NOTES" ] || return 0
  while IFS= read -r aside; do
    IFS= read -r canon || canon=""
    [ -n "$aside" ] || continue
    [ -d "$aside" ] || continue
    holder=$(read_holder "$aside/pid")
    if [ "$holder" = "$$" ] || { [ -n "$holder" ] && ! pid_is_stale "$holder"; }; then
      if [ -n "$canon" ] && [ ! -e "$canon" ]; then
        rename_exclusive "$aside" "$canon" || true
      fi
      continue
    fi
    rm -rf "$aside" || true
  done < "$STALE_NOTES"
  rm -f "$STALE_NOTES" "$STALE_NOTES.drop" || true
  return 0
}

# mkdir the reclaim directory and publish our pid into it. A dead reclaimer
# (SIGKILL after mkdir) leaves a pid that is not a live queue.sh; that
# directory is renamed aside only after a second read still says stale.
acquire_reclaim() {
  local holder spins stale_reclaim
  while :; do
    if mkdir "$RECLAIM_DIR" 2>/dev/null; then
      if publish_pid_file "$RECLAIM_DIR" && reclaim_owner_is_us; then
        RECLAIM_HELD=1
        return 0
      fi
      # Same rule as the lock directory: a failed publish must not rm a
      # directory that may already belong to another reclaimer.
      sleep 0.2
      continue
    fi
    if [ ! -d "$RECLAIM_DIR" ]; then
      continue
    fi
    holder=$(read_holder "$RECLAIM_DIR/pid")
    if [ -z "$holder" ]; then
      spins=0
      while [ "$spins" -lt 30 ]; do
        if [ ! -d "$RECLAIM_DIR" ]; then
          break
        fi
        holder=$(read_holder "$RECLAIM_DIR/pid")
        if [ -n "$holder" ]; then
          break
        fi
        spins=$((spins + 1))
        sleep 0.01
      done
    fi
    if [ "$holder" = "$$" ] && reclaim_owner_is_us; then
      RECLAIM_HELD=1
      return 0
    fi
    if [ -n "$holder" ] && ! pid_is_stale "$holder"; then
      if [ "$WAIT_ANNOUNCED" != "reclaim:$holder" ]; then
        echo "queue.sh: waiting for reclaim held by pid $holder" >&2
        WAIT_ANNOUNCED="reclaim:$holder"
      fi
      sleep 0.2
      continue
    fi
    STALE_ATTEMPT=$((STALE_ATTEMPT + 1))
    stale_reclaim="$RECLAIM_DIR.stale.$$.$STALE_ATTEMPT"
    if ! rename_exclusive "$RECLAIM_DIR" "$stale_reclaim"; then
      sleep 0.2
      continue
    fi
    note_stale "$stale_reclaim" "$RECLAIM_DIR"
    holder=$(wait_for_pid "$stale_reclaim")
    if [ "$holder" = "$$" ] || { [ -n "$holder" ] && ! pid_is_stale "$holder"; }; then
      restore_or_drop "$stale_reclaim" "$RECLAIM_DIR"
      sleep 0.2
      continue
    fi
    rm -rf "$stale_reclaim" || true
    drop_stale_note "$stale_reclaim"
  done
}

# Wait until a missing pid is published or the grace expires. Echoes the holder.
wait_for_pid() {
  local dir holder spins
  dir=$1
  holder=$(read_holder "$dir/pid")
  if [ -n "$holder" ] || [ ! -d "$dir" ]; then
    printf '%s\n' "$holder"
    return 0
  fi
  spins=0
  while [ "$spins" -lt 30 ]; do
    if [ ! -d "$dir" ]; then
      break
    fi
    holder=$(read_holder "$dir/pid")
    if [ -n "$holder" ]; then
      break
    fi
    spins=$((spins + 1))
    sleep 0.01
  done
  printf '%s\n' "$holder"
}

acquire_mkdir_lock() {
  local lock_parent holder child stale_dir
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
      if publish_pid_file "$LOCK_DIR" && lock_owner_is_us; then
        LOCK_KIND=mkdir
        WAIT_ANNOUNCED=""
        return 0
      fi
      # Publish failed or the directory no longer names us. Leave it for the
      # reclaim path. Deleting it here can remove a directory someone else
      # just created.
      sleep 0.2
      continue
    fi
    if [ ! -d "$LOCK_DIR" ]; then
      if [ ! -d "$lock_parent" ]; then
        echo "queue.sh: cannot create lock directory $LOCK_DIR" >&2
        exit 1
      fi
      continue
    fi
    holder=$(wait_for_pid "$LOCK_DIR")
    if [ -n "$holder" ] && ! pid_is_stale "$holder"; then
      if [ "$WAIT_ANNOUNCED" != "$holder" ]; then
        echo "queue.sh: waiting for lock held by pid $holder" >&2
        WAIT_ANNOUNCED=$holder
      fi
      sleep 1
      continue
    fi
    # Suspected stale. Only the reclaim holder may rename LOCK_DIR, and it
    # re-reads the pid after mkdir of the reclaim directory succeeds.
    acquire_reclaim
    if ! reclaim_owner_is_us; then
      release_reclaim
      sleep 0.2
      continue
    fi
    holder=$(wait_for_pid "$LOCK_DIR")
    if [ ! -d "$LOCK_DIR" ]; then
      if mkdir "$LOCK_DIR" 2>/dev/null && publish_pid_file "$LOCK_DIR" && lock_owner_is_us; then
        LOCK_KIND=mkdir
        release_reclaim
        WAIT_ANNOUNCED=""
        return 0
      fi
      release_reclaim
      sleep 0.2
      continue
    fi
    if [ -n "$holder" ] && ! pid_is_stale "$holder"; then
      release_reclaim
      continue
    fi
    if ! reclaim_owner_is_us; then
      release_reclaim
      sleep 0.2
      continue
    fi
    STALE_ATTEMPT=$((STALE_ATTEMPT + 1))
    stale_dir="$LOCK_DIR.stale.$$.$STALE_ATTEMPT"
    if ! rename_exclusive "$LOCK_DIR" "$stale_dir"; then
      release_reclaim
      sleep 0.2
      continue
    fi
    note_stale "$stale_dir" "$LOCK_DIR"
    holder=$(wait_for_pid "$stale_dir")
    if [ "$holder" = "$$" ] || { [ -n "$holder" ] && ! pid_is_stale "$holder"; }; then
      restore_or_drop "$stale_dir" "$LOCK_DIR"
      release_reclaim
      sleep 0.2
      continue
    fi
    child=$(read_holder "$stale_dir/child_pid")
    terminate_recorded_child "$child"
    rm -rf "$stale_dir" || true
    drop_stale_note "$stale_dir"
    if mkdir "$LOCK_DIR" 2>/dev/null && publish_pid_file "$LOCK_DIR" && lock_owner_is_us; then
      LOCK_KIND=mkdir
      release_reclaim
      WAIT_ANNOUNCED=""
      return 0
    fi
    release_reclaim
    sleep 0.2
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
trap 'release_mkdir_lock; release_reclaim; cleanup_stale_dirs' EXIT || true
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
