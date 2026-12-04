#!/usr/bin/env bash
# Print the real memory footprint (bytes) of a model server, for bench.py's memory watchdog.
#   mem.sh [--report] TARGET [auto|unified|metal|telemetry]
#   mem.sh [--report] --pid PID[,PID...] [auto|unified|metal|telemetry]
#   mem.sh --to-bytes N [B|KiB|MiB|GiB]
#
# Default stdout for auto, unified, and metal is one integer (bytes) so bench.py
# can do int(stdout). A failed probe prints "error" on stdout and exits non-zero,
# so that integer parse does not record 0. --report prints key=value lines
# (human sizes look like "18.50 GiB"). telemetry is a separate opt-in stdout:
# rss_bytes, metal_in_use_bytes, swap_used_bytes, and process_status, each on
# its own line. It is not a sum, and it is not the watchdog integer. A process
# miss keeps exit 0 so a Metal sample is not dropped; process_status=missing.
#
# Modes (Darwin). These are different measurements. Never add RSS to Metal.
#   auto      Per-process RSS (ps). This is the footprint for a PID, --pid, or a
#             process name. System-wide Metal is reported beside it and is not the cap.
#   metal     System-wide GPU "In use system memory" from ioreg. Includes every Metal
#             client (WindowServer, displays, other processes), not just the server.
#   unified   max(RSS, system Metal). Same warning: the system counter is not this
#             process. Do not point a per-process memory cap at metal or unified.
#   telemetry rss_bytes, metal_in_use_bytes, and swap_used_bytes. Never added.
# The target word "metal" selects that system counter. It is not a process name.
# A named target that matches nothing in auto mode exits non-zero. It is not 0 bytes.
# metal and unified print a warning: those totals include WindowServer and other clients.
#
# Darwin tools:
#   ioreg -r -d 1 -c IOAccelerator   (depth 1; max across nodes, not a sum)
#   ps RSS. "inference" matches basenames omlx, omlx-server, llama-server,
#   llama-cli, mlx_lm, mlx_vlm, vllm-mlx, vllm_mlx, plus python/Python -m
#   <module>, a console script whose name starts with the pattern and a dot
#   (mlx_vlm.server), and `uv`/`uvx` of those. `--with`, `--python`, `-p`, and
#   `--from` take an argument and are not the server. python -c and mlx_lm stay out.
#   sysctl -n iogpu.wired_limit_mb  (0 is the default policy, not a 0-byte cap)
#   vm_stat pageouts/swapouts are cumulative since boot.
#   sysctl -n vm.swapusage is the swap currently in use.
#
# Linux:
#   auto: nvidia-smi bytes for a PID when that PID has a row; otherwise DRM fdinfo.
#   unified: DRM only. drm-resident-* uses B/KiB/MiB/GiB (a bare number is bytes).
#   Older drm-memory-* lines are KiB, and only when that file has no drm-resident-*.
#   A client id is remembered only after a file actually has those lines.
#   docker missing, or the container not running, exits non-zero.
#   PROC_ROOT (default /proc) lets tests point at a fake tree.
#   Reading another user's fdinfo needs root. Never embed a password here.
#
# Bash 3.2 safe: no associative arrays and no bash 4 syntax.
set -euo pipefail

usage() {
  echo "usage: mem.sh [--report] TARGET [auto|unified|metal|telemetry]" >&2
  echo "       mem.sh [--report] --pid PID[,PID...] [auto|unified|metal|telemetry]" >&2
  echo "       mem.sh --to-bytes N [B|KiB|MiB|GiB]" >&2
  echo "modes: auto = per-process RSS; metal = system-wide GPU in-use;" >&2
  echo "       unified = max(RSS, system Metal), which includes other Metal clients" >&2
  echo "       telemetry = rss_bytes, metal_in_use_bytes, and swap_used_bytes, not added" >&2
  exit 2
}

# $1 value, $2 unit. Bare and B are bytes. KiB/kB/KB, MiB/MB, GiB/GB are 1024-based.
to_bytes() {
  v=${1:-}
  u=${2:-}
  case "$v" in
    ''|*[!0-9]*)
      echo "mem.sh: bad size '$v'" >&2
      exit 2
      ;;
  esac
  case "$u" in
    ""|B) printf '%s\n' "$v" ;;
    KiB|kB|KB) printf '%s\n' $((v * 1024)) ;;
    MiB|MB) printf '%s\n' $((v * 1048576)) ;;
    GiB|GB) printf '%s\n' $((v * 1073741824)) ;;
    *)
      echo "mem.sh: unknown unit '$u'" >&2
      exit 2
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

# stdout "error" is not an integer, so bench.py's int(stdout) skips the sample
# instead of storing 0. The reason goes to stderr.
fail_probe() {
  echo "mem.sh: $*" >&2
  if [ "${report:-0}" -eq 1 ]; then
    emit_darwin
  else
    echo error
  fi
  exit 1
}

INFERENCE_PATTERNS='omlx-server
omlx
llama-server
llama-cli
mlx_lm
mlx_vlm
vllm-mlx
vllm_mlx'

# Sets metal_status, metal_in_use_bytes, metal_alloc_bytes, metal_fail_reason.
# status is ok | alloc_fallback | absent | failed.
# A real "In use system memory"=0 is ok. The IOReport channel string is not a value:
# only a quoted key immediately followed by =digits counts, and duplicate nodes
# keep the max rather than a sum.
read_metal() {
  metal_status=failed
  metal_in_use_bytes=
  metal_alloc_bytes=
  metal_fail_reason="ioreg not found"
  if ! command -v ioreg >/dev/null 2>&1; then
    return 0
  fi
  ioreg_file=$(mktemp "${TMPDIR:-/tmp}/mem-ioreg.XXXXXX")
  if ! ioreg -r -d 1 -c IOAccelerator >"$ioreg_file" 2>/dev/null; then
    rm -f "$ioreg_file"
    metal_fail_reason="ioreg failed"
    return 0
  fi
  parsed=$(awk '
    function take(kind, val) {
      if (kind == "in") {
        if (in_found == 0 || val > in_max) in_max = val
        in_found = 1
      } else {
        if (al_found == 0 || val > al_max) al_max = val
        al_found = 1
      }
    }
    function harvest(s, re, kind,   token) {
      while (match(s, re)) {
        token = substr(s, RSTART, RLENGTH)
        sub(/^.*[[:space:]]*=[[:space:]]*/, "", token)
        take(kind, token + 0)
        s = substr(s, RSTART + RLENGTH)
      }
    }
    BEGIN { in_found = 0; al_found = 0; in_max = 0; al_max = 0 }
    {
      # A regex constant passed as an argument is evaluated to 1/0, not the pattern.
      harvest($0, "\"In use system memory\"[[:space:]]*=[[:space:]]*[0-9]+", "in")
      harvest($0, "\"Alloc system memory\"[[:space:]]*=[[:space:]]*[0-9]+", "al")
    }
    END { printf "%d %.0f %d %.0f\n", in_found + 0, in_max + 0, al_found + 0, al_max + 0 }
  ' "$ioreg_file")
  rm -f "$ioreg_file"
  in_found=${parsed%% *}
  rest=${parsed#* }
  in_max=${rest%% *}
  rest=${rest#* }
  al_found=${rest%% *}
  al_max=${rest#* }
  only_digits "$in_found" || in_found=0
  only_digits "$al_found" || al_found=0
  only_digits "$in_max" || in_max=0
  only_digits "$al_max" || al_max=0
  if [ "$al_found" -eq 1 ]; then
    metal_alloc_bytes=$al_max
  fi
  if [ "$in_found" -eq 1 ]; then
    metal_status=ok
    metal_in_use_bytes=$in_max
    metal_fail_reason=
  elif [ "$al_found" -eq 1 ]; then
    metal_status=alloc_fallback
    metal_fail_reason=
  else
    metal_status=absent
    metal_fail_reason="ioreg has neither \"In use system memory\" nor \"Alloc system memory\""
  fi
}

# 0 from iogpu.wired_limit_mb is the factory / default policy, not a 0-byte ceiling.
read_wired() {
  wired_mb=unavailable
  wired_bytes=
  wired_human=unavailable
  if ! command -v sysctl >/dev/null 2>&1; then
    return 0
  fi
  raw=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || true)
  raw=$(printf '%s' "$raw" | tr -d '[:space:]')
  if ! only_digits "$raw"; then
    return 0
  fi
  if [ "$raw" -eq 0 ]; then
    wired_mb=0
    wired_bytes=
    wired_human=default
    return 0
  fi
  wired_mb=$raw
  wired_bytes=$((raw * 1048576))
  wired_human=$(human_bytes "$wired_bytes")
}

# vm.swapusage looks like: total = 1024.00M  used = 0.25M  free = 1023.75M
read_swap_usage() {
  swap_used_bytes=
  swap_used=unavailable
  if ! command -v sysctl >/dev/null 2>&1; then
    return 0
  fi
  raw=$(LC_ALL=C sysctl -n vm.swapusage 2>/dev/null || true)
  if [ -z "$raw" ]; then
    return 0
  fi
  bytes=$(printf '%s\n' "$raw" | awk '
    {
      if (match($0, /used[[:space:]]*=[[:space:]]*[0-9][0-9.,]*[KkMmGg]?/)) {
        token = substr($0, RSTART, RLENGTH)
        sub(/^used[[:space:]]*=[[:space:]]*/, "", token)
        unit = ""
        if (token ~ /[A-Za-z]$/) {
          unit = substr(token, length(token), 1)
          token = substr(token, 1, length(token) - 1)
        }
        last_dot = 0
        last_comma = 0
        nchar = length(token)
        for (i = 1; i <= nchar; i++) {
          ch = substr(token, i, 1)
          if (ch == ".") last_dot = i
          else if (ch == ",") last_comma = i
        }
        if (last_dot && last_comma) {
          if (last_comma > last_dot) {
            gsub(/\./, "", token)
            gsub(/,/, ".", token)
          } else {
            gsub(/,/, "", token)
          }
        } else if (last_comma) {
          gsub(/,/, ".", token)
        }
        mult = 1
        if (unit == "K" || unit == "k") mult = 1024
        else if (unit == "M" || unit == "m") mult = 1048576
        else if (unit == "G" || unit == "g") mult = 1073741824
        printf "%.0f\n", (token + 0) * mult
        found = 1
        exit
      }
    }
    END { if (!found) print "" }
  ')
  if only_digits "$bytes"; then
    swap_used_bytes=$bytes
    swap_used=$(human_bytes "$bytes")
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

# Pageouts and Swapouts count events since boot. They are not the swap gauge.
read_vm() {
  page_size=0
  pageouts_since_boot=0
  swapouts_since_boot=0
  pageouts_since_boot_bytes=0
  swapouts_since_boot_bytes=0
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
  pageouts_since_boot=$(vm_label_count Pageouts)
  swapouts_since_boot=$(vm_label_count Swapouts)
  only_digits "$page_size" || page_size=0
  only_digits "$pageouts_since_boot" || pageouts_since_boot=0
  only_digits "$swapouts_since_boot" || swapouts_since_boot=0
  if [ "$page_size" -gt 0 ]; then
    pageouts_since_boot_bytes=$((pageouts_since_boot * page_size))
    swapouts_since_boot_bytes=$((swapouts_since_boot * page_size))
  fi
}

# Echoes "rss_kb match_count". match_count is how many pids ps actually printed.
rss_query() {
  total=0
  found=0
  if ! command -v ps >/dev/null 2>&1; then
    echo "0 0"
    return 0
  fi
  for p in "$@"; do
    [ -n "$p" ] || continue
    is_pid "$p" || continue
    line=$(ps -o rss= -p "$p" 2>/dev/null | awk 'NF { s += $1; n++ } END { printf "%.0f %d\n", s + 0, n + 0 }' || true)
    kb=${line%% *}
    n=${line##* }
    only_digits "$kb" || kb=0
    only_digits "$n" || n=0
    total=$((total + kb))
    found=$((found + n))
  done
  printf '%s %s\n' "$total" "$found"
}

# $1 is a newline-separated list of executable basenames (or python -m module names).
# Sets rss_kb and rss_matches. Matches the basename, not a raw substring of the
# command line. python/python3* also match their -m module (mlx_lm matches
# mlx_lm.server; mlx_vlm matches mlx_vlm.server; neither matches the other,
# and a bare python command is not a pattern).
# Not called from a command substitution: Bash 3.2 has no BASHPID.
collect_rss_kb() {
  pat_list=$1
  rss_kb=0
  rss_matches=0
  if ! command -v ps >/dev/null 2>&1; then
    return 0
  fi
  pat_file=$(mktemp "${TMPDIR:-/tmp}/mem-pat.XXXXXX")
  ps_file=$(mktemp "${TMPDIR:-/tmp}/mem-ps.XXXXXX")
  printf '%s\n' "$pat_list" >"$pat_file"
  # Direct child, so a command line whose pid is this shell can be skipped.
  ps -ax -o pid=,rss=,command= >"$ps_file" 2>/dev/null || true
  parsed=$(awk -v skip1="$$" -v skip2="${PPID:-}" '
    function base_of(path,    n, parts) {
      n = split(path, parts, "/")
      return parts[n]
    }
    function is_python(name) {
      return tolower(name) ~ /^python([0-9].*)?$/
    }
    function name_hit(name, pat) {
      if (name == pat) return 1
      if (index(name, pat ".") == 1) return 1
      return 0
    }
    NR == FNR {
      if ($0 != "") pats[++npat] = $0
      next
    }
    {
      pid = $1
      rss = $2 + 0
      if (pid == "" || pid == skip1 || pid == skip2) next
      cmd = $0
      sub(/^[[:space:]]*[0-9]+[[:space:]]+[0-9]+[[:space:]]*/, "", cmd)
      ntok = split(cmd, tok, " ")
      argv0 = tok[1]
      base = base_of(argv0)
      mod = ""
      if (is_python(base)) {
        for (i = 1; i <= ntok; i++) {
          if (tok[i] == "-m" && i < ntok) { mod = tok[i + 1]; break }
        }
      }
      hit = 0
      for (i = 1; i <= npat; i++) {
        pat = pats[i]
        if (name_hit(base, pat)) hit = 1
        else if (mod != "" && name_hit(mod, pat)) hit = 1
        else if (tolower(base) == "uv" || tolower(base) == "uvx") {
          past_c = 0
          skip_arg = 0
          for (j = 2; j <= ntok; j++) {
            if (past_c) continue
            if (skip_arg) { skip_arg = 0; continue }
            if (tok[j] == "-c") { past_c = 1; continue }
            if (tok[j] == "-m" && j < ntok && name_hit(tok[j + 1], pat)) { hit = 1; break }
            if (tok[j] == "--with" || tok[j] == "--with-editable" || tok[j] == "--python" || tok[j] == "-p" || tok[j] == "--from") {
              skip_arg = 1
              continue
            }
            if (tok[j] ~ /^-/) continue
            if (is_python(base_of(tok[j]))) continue
            if (name_hit(base_of(tok[j]), pat)) { hit = 1; break }
          }
        }
      }
      if (hit && !(pid in seen)) {
        seen[pid] = 1
        sum += rss
        count++
      }
    }
    END { printf "%.0f %d\n", sum + 0, count + 0 }
  ' "$pat_file" "$ps_file")
  rm -f "$pat_file" "$ps_file"
  rss_kb=${parsed%% *}
  rss_matches=${parsed##* }
  only_digits "$rss_kb" || rss_kb=0
  only_digits "$rss_matches" || rss_matches=0
}

emit_darwin() {
  if [ -n "${metal_in_use_bytes:-}" ] || [ "${metal_in_use_bytes:-}" = "0" ]; then
    if [ "${metal_status:-}" = "ok" ]; then
      metal_in_use_human=$(human_bytes "$metal_in_use_bytes")
    else
      metal_in_use_human=
    fi
  else
    metal_in_use_human=
  fi
  if [ "${metal_status:-}" = "ok" ]; then
    metal_in_use_human=$(human_bytes "${metal_in_use_bytes:-0}")
  fi
  if [ -n "${metal_alloc_bytes:-}" ]; then
    metal_alloc_human=$(human_bytes "$metal_alloc_bytes")
  else
    metal_alloc_human=
  fi
  if [ -n "${process_rss_bytes:-}" ] || [ "${process_rss_bytes:-0}" = "0" ]; then
    process_rss_human=$(human_bytes "${process_rss_bytes:-0}")
  else
    process_rss_human=
  fi
  if [ -n "${footprint:-}" ]; then
    foot_human=$(human_bytes "$footprint")
  else
    foot_human=
  fi
  if [ "$report" -eq 1 ]; then
    printf '%s\n' \
      "process_rss_bytes=${process_rss_bytes:-}" \
      "process_rss=${process_rss_human:-}" \
      "rss_bytes=${process_rss_bytes:-}" \
      "rss=${process_rss_human:-}" \
      "metal_in_use_bytes=${metal_in_use_bytes:-}" \
      "metal_in_use=${metal_in_use_human:-}" \
      "metal_alloc_bytes=${metal_alloc_bytes:-}" \
      "metal_alloc=${metal_alloc_human:-}" \
      "metal_in_use_status=${metal_status:-failed}" \
      "wired_limit_mb=${wired_mb:-unavailable}" \
      "wired_limit_bytes=${wired_bytes:-}" \
      "wired_limit=${wired_human:-unavailable}" \
      "page_size=${page_size:-0}" \
      "pageouts_since_boot=${pageouts_since_boot:-0}" \
      "pageouts_since_boot_bytes=${pageouts_since_boot_bytes:-0}" \
      "swapouts_since_boot=${swapouts_since_boot:-0}" \
      "swapouts_since_boot_bytes=${swapouts_since_boot_bytes:-0}" \
      "swap_used_bytes=${swap_used_bytes:-}" \
      "swap_used=${swap_used:-unavailable}" \
      "footprint_bytes=${footprint:-}" \
      "footprint=${foot_human:-}"
  else
    printf '%s\n' "${footprint:-error}"
    printf 'process_rss=%s metal_in_use=%s metal_in_use_status=%s wired_limit=%s swap_used=%s footprint=%s\n' \
      "${process_rss_human:-}" "${metal_in_use_human:-}" "${metal_status:-failed}" \
      "${wired_human:-unavailable}" "${swap_used:-unavailable}" "${foot_human:-}" >&2
  fi
}

# Opt-in Darwin telemetry. Separate keys, never a sum, and not the watchdog integer.
# A missing process leaves rss_bytes empty and process_status=missing, and still
# exits 0 so a Metal sample is not dropped. Metal in-use is empty unless status
# is ok (Alloc is a different counter and is not substituted). Swap is empty
# when vm.swapusage could not be read.
emit_telemetry() {
  rss_out=
  status=missing
  if [ "$rss_matches" -gt 0 ]; then
    rss_out=$process_rss_bytes
    status=ok
  fi
  metal_out=
  if [ "$metal_status" = "ok" ]; then
    metal_out=$metal_in_use_bytes
  fi
  echo "mem.sh: telemetry lists rss_bytes, metal_in_use_bytes, and swap_used_bytes separately; it does not add them" >&2
  printf '%s\n' \
    "rss_bytes=${rss_out}" \
    "metal_in_use_bytes=${metal_out}" \
    "swap_used_bytes=${swap_used_bytes:-}" \
    "process_status=${status}"
}

darwin_main() {
  metal_status=failed
  metal_in_use_bytes=
  metal_alloc_bytes=
  metal_fail_reason=
  process_rss_bytes=0
  rss_kb=0
  rss_matches=0
  footprint=
  read_metal
  read_wired
  read_swap_usage
  read_vm

  if [ "$pidmode" -eq 1 ]; then
    # shellcheck disable=SC2086
    q=$(rss_query $pids)
    rss_kb=${q%% *}
    rss_matches=${q##* }
  elif is_pid "$target"; then
    q=$(rss_query "$target")
    rss_kb=${q%% *}
    rss_matches=${q##* }
  else
    case "$target" in
      metal|inference) pats=$INFERENCE_PATTERNS ;;
      *) pats=$target ;;
    esac
    collect_rss_kb "$pats"
  fi
  only_digits "$rss_kb" || rss_kb=0
  only_digits "$rss_matches" || rss_matches=0
  process_rss_bytes=$((rss_kb * 1024))

  # A numeric pid, --pid, or a process name that matches nothing is not 0 bytes.
  # auto fails closed. metal/unified still have a system counter, so they warn.
  if [ "$rss_matches" -eq 0 ] && { [ "$pidmode" -eq 1 ] || [ "$target" != "metal" ]; }; then
    if [ "$pidmode" -eq 1 ]; then
      miss_msg="no such pid: $pids"
    elif is_pid "$target"; then
      miss_msg="no such pid: $target"
    else
      miss_msg="no process matched '$target'"
    fi
    if [ "$mode" = "auto" ]; then
      fail_probe "$miss_msg"
    fi
    echo "mem.sh: warning: $miss_msg" >&2
  fi

  # telemetry does not fail closed on a miss or a missing Metal counter.
  # auto/unified/metal keep the integer stdout contract below.
  if [ "$mode" = "telemetry" ]; then
    emit_telemetry
    exit 0
  fi

  use_metal=0
  if [ "$mode" = "metal" ] || { [ "$pidmode" -eq 0 ] && [ "$target" = "metal" ]; }; then
    use_metal=1
  fi
  if [ "$use_metal" -eq 1 ] || [ "$mode" = "unified" ]; then
    if [ "$metal_status" = "failed" ] || [ "$metal_status" = "absent" ]; then
      fail_probe "${metal_fail_reason:-Metal probe failed}"
    fi
  fi

  metal_figure=
  if [ "$metal_status" = "ok" ]; then
    metal_figure=$metal_in_use_bytes
  elif [ "$metal_status" = "alloc_fallback" ]; then
    metal_figure=$metal_alloc_bytes
  fi

  if [ "$use_metal" -eq 1 ]; then
    footprint=$metal_figure
  elif [ "$mode" = "unified" ]; then
    if [ "$metal_figure" -gt "$process_rss_bytes" ]; then
      footprint=$metal_figure
    else
      footprint=$process_rss_bytes
    fi
  else
    footprint=$process_rss_bytes
  fi

  if [ "$metal_status" = "alloc_fallback" ] && [ "${footprint:-}" = "${metal_figure:-}" ]; then
    echo "mem.sh: \"In use system memory\" absent; using \"Alloc system memory\"" >&2
  fi
  if [ "$mode" = "auto" ] && [ "$use_metal" -eq 0 ]; then
    if [ "$metal_status" = "failed" ] || [ "$metal_status" = "absent" ]; then
      echo "mem.sh: Metal probe failed (${metal_fail_reason:-unknown}); footprint is per-process RSS" >&2
    fi
  fi

  emit_darwin
  if [ "$use_metal" -eq 1 ] || [ "$mode" = "unified" ]; then
    echo "mem.sh: warning: system-wide Metal includes other clients such as WindowServer; not a per-process cap" >&2
  fi
}

# Prints bytes, or nothing when the file has neither drm-resident-* nor drm-memory-*.
# resident wins; memory lines are KiB and are not added on top of resident lines.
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
    /^[[:space:]]*drm-resident-/ { res++; rs += mul($2, $3); next }
    /^[[:space:]]*drm-memory-/ { mem++; ms += ($2 + 0) * 1024; next }
    END {
      if (res > 0) printf "%.0f\n", rs + 0
      else if (mem > 0) printf "%.0f\n", ms + 0
    }
  ' "$1"
}

drm_client_id() {
  awk '/^[[:space:]]*drm-client-id:/ { print $2; exit }' "$1" 2>/dev/null || true
}

# Sum DRM bytes across pids. A client id is recorded only once a file has sizes.
drm_bytes() {
  root=${PROC_ROOT:-/proc}
  total=0
  seen=" "
  for p in "$@"; do
    [ -n "$p" ] || continue
    dir="$root/$p/fdinfo"
    [ -d "$dir" ] || continue
    for f in "$dir"/*; do
      [ -f "$f" ] || continue
      id=$(drm_client_id "$f")
      is_pid "$id" || continue
      part=$(drm_file_bytes "$f" || true)
      if [ -z "$part" ]; then
        continue
      fi
      case "$seen" in
        *" $id "*) continue ;;
      esac
      seen="$seen$id "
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
    [ -n "$p" ] || continue
    kb=$(awk '/^RssAnon:/ { print $2; exit }' "$root/$p/status" 2>/dev/null || true)
    only_digits "$kb" || kb=0
    total=$((total + kb * 1024))
  done
  printf '%s\n' "$total"
}

# Echoes "hit BYTES" when this pid has at least one nvidia-smi row (0 MiB is a hit).
nvidia_pid_line() {
  pid=$1
  printf '%s\n' "$nvidia_table" | awk -v p="$pid" '
    {
      comma = index($0, ",")
      if (comma == 0) next
      pidf = substr($0, 1, comma - 1)
      rest = substr($0, comma + 1)
      sub(/^[ \t]+/, "", pidf)
      sub(/[ \t]+$/, "", pidf)
      sub(/^[ \t]+/, "", rest)
      sub(/[ \t]+$/, "", rest)
      split(rest, f, " ")
      if (pidf == p) { s += (f[1] + 0) * 1048576; n++ }
    }
    END {
      if (n > 0) printf "hit %.0f\n", s + 0
      else printf "miss 0\n"
    }
  '
}

gpu_from_pids() {
  gpu_total=0
  if [ "$mode" != "unified" ] && command -v nvidia-smi >/dev/null 2>&1; then
    nvidia_table=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
    miss=
    for p in "$@"; do
      [ -n "$p" ] || continue
      line=$(nvidia_pid_line "$p")
      kind=${line%% *}
      bytes=${line##* }
      if [ "$kind" = "hit" ]; then
        only_digits "$bytes" || bytes=0
        gpu_total=$((gpu_total + bytes))
      else
        miss="$miss $p"
      fi
    done
    if [ -n "$miss" ]; then
      # shellcheck disable=SC2086
      extra=$(drm_bytes $miss)
      only_digits "$extra" || extra=0
      gpu_total=$((gpu_total + extra))
    fi
  else
    # shellcheck disable=SC2086
    gpu_total=$(drm_bytes "$@")
  fi
  printf '%s\n' "$gpu_total"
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

linux_die() {
  echo "mem.sh: $*" >&2
  echo error
  exit 1
}

linux_main() {
  anon=0
  if [ "$pidmode" -eq 0 ]; then
    if ! command -v docker >/dev/null 2>&1; then
      linux_die "docker not found; cannot inspect container '$target'"
    fi
    pids=$(docker top "$target" -eo pid 2>/dev/null | tail -n +2 | tr '\n' ' ' || true)
    if [ -z "$pids" ]; then
      linux_die "container '$target' not found or not running"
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
  # shellcheck disable=SC2086
  gpu=$(gpu_from_pids $pids)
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

case "$mode" in
  auto|unified|metal|telemetry) ;;
  *)
    echo "mem.sh: unknown mode '$mode'" >&2
    exit 2
    ;;
esac

os=$(uname -s 2>/dev/null || echo unknown)
if [ "$mode" = "telemetry" ] && [ "$os" != "Darwin" ]; then
  echo "mem.sh: telemetry is Darwin Metal in-use and vm.swapusage; fields are empty on this OS" >&2
  printf '%s\n' "rss_bytes=" "metal_in_use_bytes=" "swap_used_bytes=" "process_status=missing"
  exit 0
fi
if [ "$os" = "Darwin" ]; then
  darwin_main
else
  linux_main
fi
