#!/usr/bin/env bash
# Print the real memory footprint (bytes) of a model server, for bench.py's memory watchdog.
#   mem.sh [--report] TARGET [auto|unified|metal]
#   mem.sh [--report] --pid PID[,PID...] [auto|unified|metal]
#   mem.sh --to-bytes N [B|KiB|MiB|GiB]
#
# Default stdout is one integer (bytes) so bench.py can keep doing int(stdout).
# --report prints key=value lines, including human sizes (for example "16.00 GiB").
#
# Darwin (Apple Silicon / Metal):
#   Metal "In use system memory" from ioreg (system-wide GPU residency).
#   Target RSS from ps. TARGET may be a PID, a fixed command substring, "metal",
#   or "inference" (omlx-server, llama-server, llama-cli, mlx_lm, vllm-mlx, vllm_mlx).
#   GPU wired cap from `sysctl -n iogpu.wired_limit_mb` (unavailable and 0 are not errors).
#   Swap pressure from vm_stat Pageouts and Swapouts.
#   Footprint: metal target or mode -> Metal in-use; unified -> max(RSS, Metal);
#   otherwise RSS. A one-line summary is written to stderr unless --report is set.
#
# Linux:
#   Discrete NVIDIA: nvidia-smi used memory of the container's processes + anon.
#   Unified (Intel/AMD iGPU): drm-resident-* from /proc/<pid>/fdinfo, deduplicated by
#   drm-client-id, plus cgroup anon (RssAnon for --pid). The kernel prints those sizes
#   in B, KiB, MiB, or GiB depending on alignment; a bare number is bytes. Assuming KiB
#   undercounts MiB-aligned allocations 1024x.
#   PROC_ROOT (default /proc) lets tests point the probe at a fake tree.
#   Reading another user's fdinfo needs root. Never embed a password here.
#
# Bash 3.2 safe: no associative arrays and no bash 4 syntax.
set -euo pipefail

usage() {
  echo "usage: mem.sh [--report] TARGET [auto|unified|metal]" >&2
  echo "       mem.sh [--report] --pid PID[,PID...] [auto|unified|metal]" >&2
  echo "       mem.sh --to-bytes N [B|KiB|MiB|GiB]" >&2
  exit 2
}

# $1 value, $2 unit. Bare and B are bytes. KiB/kB/KB, MiB/MB, GiB/GB are 1024-based.
to_bytes() {
  v=${1:-}
  u=${2:-}
  case "$v" in
    ''|*[!0-9]*)
      echo "mem.sh: bad size '$v'" >&2
      echo 0
      return 0
      ;;
  esac
  case "$u" in
    ""|B) printf '%s\n' "$v" ;;
    KiB|kB|KB) printf '%s\n' $((v * 1024)) ;;
    MiB|MB) printf '%s\n' $((v * 1048576)) ;;
    GiB|GB) printf '%s\n' $((v * 1073741824)) ;;
    *)
      echo "mem.sh: unknown unit '$u'" >&2
      echo 0
      ;;
  esac
}

human_bytes() {
  awk -v b="${1:-0}" 'BEGIN {
    b += 0
    if (b < 0) b = 0
    split("B KiB MiB GiB TiB", u, " ")
    i = 1
    x = b
    while (x >= 1024 && i < 5) { x /= 1024; i++ }
    if (i == 1) printf "%d %s\n", x, u[i]
    else printf "%.2f %s\n", x, u[i]
  }'
}

is_pid() {
  case "$1" in
    ''|*[!0-9]*) return 1 ;;
    *) return 0 ;;
  esac
}

only_digits() {
  case "${1:-}" in
    ''|*[!0-9]*) return 1 ;;
    *) return 0 ;;
  esac
}

INFERENCE_PATTERNS='omlx-server
llama-server
llama-cli
mlx_lm
vllm-mlx
vllm_mlx'

read_metal_bytes() {
  if ! command -v ioreg >/dev/null 2>&1; then
    echo 0
    return 0
  fi
  raw=$(ioreg -r -c IOAccelerator 2>/dev/null || true)
  printf '%s\n' "$raw" | awk '
    {
      s = $0
      while (match(s, /"In use system memory"[[:space:]]*=[[:space:]]*[0-9]+/)) {
        token = substr(s, RSTART, RLENGTH)
        sub(/^.*[[:space:]]*=[[:space:]]*/, "", token)
        sum += token
        s = substr(s, RSTART + RLENGTH)
      }
    }
    END { printf "%.0f\n", sum + 0 }
  '
}

# Sets wired_mb, wired_bytes, wired_human. Missing sysctl or a non-numeric
# answer is "unavailable". A real 0 is kept as 0 (no cap configured).
read_wired() {
  wired_mb=unavailable
  wired_bytes=0
  wired_human=unavailable
  if ! command -v sysctl >/dev/null 2>&1; then
    return 0
  fi
  raw=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || true)
  raw=$(printf '%s' "$raw" | tr -d '[:space:]')
  if ! only_digits "$raw"; then
    return 0
  fi
  wired_mb=$raw
  wired_bytes=$((raw * 1048576))
  if [ "$raw" -eq 0 ]; then
    wired_human=0
  else
    wired_human=$(human_bytes "$wired_bytes")
  fi
}

vm_label_count() {
  printf '%s\n' "$vm_text" | awk -v label="$1" '
    $1 == label ":" {
      gsub(/[^0-9]/, "", $2)
      v = $2 + 0
      found = 1
      exit
    }
    END { printf "%.0f\n", (found ? v : 0) }
  '
}

read_vm() {
  page_size=0
  pageouts=0
  swapouts=0
  pageouts_bytes=0
  swapouts_bytes=0
  vm_text=
  if ! command -v vm_stat >/dev/null 2>&1; then
    return 0
  fi
  vm_text=$(vm_stat 2>/dev/null || true)
  page_size=$(printf '%s\n' "$vm_text" | awk '
    /page size of/ {
      for (i = 1; i <= NF; i++) if ($i ~ /^[0-9]+$/) { v = $i; found = 1; exit }
    }
    END { printf "%.0f\n", (found ? v : 0) }
  ')
  pageouts=$(vm_label_count Pageouts)
  swapouts=$(vm_label_count Swapouts)
  only_digits "$page_size" || page_size=0
  only_digits "$pageouts" || pageouts=0
  only_digits "$swapouts" || swapouts=0
  if [ "$page_size" -gt 0 ]; then
    pageouts_bytes=$((pageouts * page_size))
    swapouts_bytes=$((swapouts * page_size))
  fi
}

rss_kb_for_pids() {
  total=0
  if ! command -v ps >/dev/null 2>&1; then
    echo 0
    return 0
  fi
  for p in "$@"; do
    is_pid "$p" || continue
    kb=$(ps -o rss= -p "$p" 2>/dev/null | awk '{s += $1} END {printf "%.0f\n", s + 0}' || true)
    only_digits "$kb" || kb=0
    total=$((total + kb))
  done
  printf '%s\n' "$total"
}

# $1 is a newline-separated list of fixed substrings (not a regex).
# Sets rss_kb. Not called from a command substitution: $$ must be this process,
# because Bash 3.2 has no BASHPID and a subshell would hide the probe's pid.
# Skips this script and its parent so `mem.sh omlx-server` does not count itself.
collect_rss_kb() {
  pat_list=$1
  sum=0
  seen=" "
  rss_kb=0
  if ! command -v ps >/dev/null 2>&1; then
    return 0
  fi
  # Run ps as a direct child. A command substitution would leave a subshell
  # between us and ps, so ps's parent would not be $$ (Bash 3.2 has no BASHPID).
  ps_file=$(mktemp "${TMPDIR:-/tmp}/mem-ps.XXXXXX")
  ps -ax -o pid=,rss=,command= >"$ps_file" 2>/dev/null || true
  ps_snapshot=$(cat "$ps_file")
  rm -f "$ps_file"
  oldifs=$IFS
  set -f
  IFS='
'
  for pat in $pat_list; do
    [ -n "$pat" ] || continue
    matches=$(printf '%s\n' "$ps_snapshot" | awk -v pat="$pat" -v skip1="$$" -v skip2="${PPID:-}" '
      {
        pid = $1
        rss = $2 + 0
        if (pid == "" || pid == skip1 || pid == skip2) next
        cmd = $0
        sub(/^[[:space:]]*[0-9]+[[:space:]]+[0-9]+[[:space:]]*/, "", cmd)
        if (index(cmd, pat) > 0) printf "%.0f %.0f\n", pid, rss
      }
    ')
    for line in $matches; do
      pid=${line%% *}
      rss=${line##* }
      is_pid "$pid" || continue
      case "$seen" in
        *" $pid "*) continue ;;
      esac
      seen="$seen$pid "
      sum=$((sum + rss))
    done
  done
  IFS=$oldifs
  set +f
  rss_kb=$sum
}

emit_darwin() {
  if [ "$report" -eq 1 ]; then
    printf '%s\n' \
      "metal_in_use_bytes=$metal_bytes" \
      "metal_in_use=$metal_human" \
      "rss_bytes=$rss_bytes" \
      "rss=$rss_human" \
      "wired_limit_mb=$wired_mb" \
      "wired_limit_bytes=$wired_bytes" \
      "wired_limit=$wired_human" \
      "page_size=$page_size" \
      "pageouts=$pageouts" \
      "pageouts_bytes=$pageouts_bytes" \
      "swapouts=$swapouts" \
      "swapouts_bytes=$swapouts_bytes" \
      "footprint_bytes=$footprint" \
      "footprint=$foot_human"
  else
    printf '%s\n' "$footprint"
    printf 'metal_in_use=%s rss=%s wired_limit_mb=%s pageouts=%s swapouts=%s footprint=%s\n' \
      "$metal_human" "$rss_human" "$wired_mb" "$pageouts" "$swapouts" "$foot_human" >&2
  fi
}

darwin_main() {
  metal_bytes=$(read_metal_bytes)
  only_digits "$metal_bytes" || metal_bytes=0
  read_wired
  read_vm

  if [ "$pidmode" -eq 1 ]; then
    # shellcheck disable=SC2086
    rss_kb=$(rss_kb_for_pids $pids)
  elif is_pid "$target"; then
    rss_kb=$(rss_kb_for_pids "$target")
  else
    case "$target" in
      metal|inference) pats=$INFERENCE_PATTERNS ;;
      *) pats=$target ;;
    esac
    collect_rss_kb "$pats"
  fi
  only_digits "$rss_kb" || rss_kb=0
  rss_bytes=$((rss_kb * 1024))

  use_metal=0
  if [ "$mode" = "metal" ] || { [ "$pidmode" -eq 0 ] && [ "$target" = "metal" ]; }; then
    use_metal=1
  fi
  if [ "$use_metal" -eq 1 ]; then
    footprint=$metal_bytes
  elif [ "$mode" = "unified" ]; then
    if [ "$metal_bytes" -gt "$rss_bytes" ]; then
      footprint=$metal_bytes
    else
      footprint=$rss_bytes
    fi
  else
    footprint=$rss_bytes
  fi

  metal_human=$(human_bytes "$metal_bytes")
  rss_human=$(human_bytes "$rss_bytes")
  foot_human=$(human_bytes "$footprint")
  emit_darwin
}

drm_file_bytes() {
  awk '
    function mul(v, u) {
      if (u == "" || u == "B") return v + 0
      if (u == "KiB" || u == "kB" || u == "KB") return (v + 0) * 1024
      if (u == "MiB" || u == "MB") return (v + 0) * 1048576
      if (u == "GiB" || u == "GB") return (v + 0) * 1073741824
      printf "mem.sh: unknown unit \"%s\"\n", u > "/dev/stderr"
      return 0
    }
    /^[[:space:]]*drm-resident-/ { s += mul($2, $3) }
    END { printf "%.0f\n", s + 0 }
  ' "$1"
}

drm_client_id() {
  awk '/^[[:space:]]*drm-client-id:/ { print $2; exit }' "$1" 2>/dev/null || true
}

# Sum drm-resident-* across the given pids, once per drm-client-id.
drm_bytes() {
  root=${PROC_ROOT:-/proc}
  total=0
  seen=" "
  for p in "$@"; do
    dir="$root/$p/fdinfo"
    [ -d "$dir" ] || continue
    for f in "$dir"/*; do
      [ -f "$f" ] || continue
      id=$(drm_client_id "$f")
      is_pid "$id" || continue
      case "$seen" in
        *" $id "*) continue ;;
      esac
      seen="$seen$id "
      part=$(drm_file_bytes "$f" || true)
      only_digits "$part" || part=0
      total=$((total + part))
    done
  done
  printf '%s\n' "$total"
}

pid_anon_bytes() {
  root=${PROC_ROOT:-/proc}
  total=0
  for p in "$@"; do
    kb=$(awk '/^RssAnon:/ { print $2; exit }' "$root/$p/status" 2>/dev/null || true)
    only_digits "$kb" || kb=0
    total=$((total + kb * 1024))
  done
  printf '%s\n' "$total"
}

nvidia_bytes() {
  total=0
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo 0
    return 0
  fi
  table=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
  for p in "$@"; do
    m=$(printf '%s\n' "$table" | awk -F', ' -v p="$p" '$1 == p { s += $2 } END { printf "%.0f\n", s + 0 }')
    only_digits "$m" || m=0
    total=$((total + m * 1048576))
  done
  printf '%s\n' "$total"
}

emit_linux() {
  gpu=$1
  anon=$2
  only_digits "$gpu" || gpu=0
  only_digits "$anon" || anon=0
  total=$((gpu + anon))
  if [ "$report" -eq 1 ]; then
    human=$(human_bytes "$total")
    printf '%s\n' \
      "gpu_bytes=$gpu" \
      "anon_bytes=$anon" \
      "footprint_bytes=$total" \
      "footprint=$human"
  else
    printf '%s\n' "$total"
  fi
}

linux_main() {
  anon=0
  if [ "$pidmode" -eq 0 ]; then
    pids=$(docker top "$target" -eo pid 2>/dev/null | tail -n +2 | tr '\n' ' ' || true)
    if [ -z "$pids" ]; then
      emit_linux 0 0
      return 0
    fi
    cid=$(docker inspect -f '{{.Id}}' "$target" 2>/dev/null || true)
    if [ -n "$cid" ]; then
      cg=$(ls -d "/sys/fs/cgroup/system.slice/docker-$cid.scope" "/sys/fs/cgroup/docker/$cid" 2>/dev/null | head -n 1 || true)
      if [ -n "${cg:-}" ] && [ -r "$cg/memory.stat" ]; then
        anon=$(awk '/^anon / { print $2; exit }' "$cg/memory.stat" 2>/dev/null || true)
      fi
    fi
  fi
  only_digits "$anon" || anon=0
  if [ "$anon" -eq 0 ]; then
    # shellcheck disable=SC2086
    anon=$(pid_anon_bytes $pids)
  fi
  if [ "$mode" != "unified" ] && command -v nvidia-smi >/dev/null 2>&1; then
    # shellcheck disable=SC2086
    gpu=$(nvidia_bytes $pids)
  else
    # shellcheck disable=SC2086
    gpu=$(drm_bytes $pids)
  fi
  emit_linux "$gpu" "$anon"
}

report=0
pidmode=0
pids=
target=
mode=auto

while [ $# -gt 0 ]; do
  case "$1" in
    --report)
      report=1
      shift
      ;;
    --to-bytes)
      [ $# -ge 2 ] || usage
      to_bytes "$2" "${3:-}"
      exit 0
      ;;
    --pid)
      [ $# -ge 2 ] || usage
      pidmode=1
      pids=$(printf '%s' "$2" | tr ',' ' ')
      shift 2
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "mem.sh: unknown option $1" >&2
      usage
      ;;
    *)
      break
      ;;
  esac
done

if [ "$pidmode" -eq 1 ]; then
  mode=${1:-auto}
  [ $# -le 1 ] || usage
else
  [ $# -ge 1 ] || usage
  target=$1
  mode=${2:-auto}
  [ $# -le 2 ] || usage
fi

os=$(uname -s 2>/dev/null || echo unknown)
if [ "$os" = "Darwin" ]; then
  darwin_main
else
  linux_main
fi
