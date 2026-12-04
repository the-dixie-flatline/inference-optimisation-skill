#!/usr/bin/env bash
# Mocked unit tests for mem.sh. Bash 3.2 compatible (no associative arrays, no mapfile).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MEM="$ROOT/skills/inference-optimisation/scripts/mem.sh"
ORIG_PATH=$PATH

pass=0
fail=0

assert_eq() {
  name=$1
  want=$2
  got=$3
  if [ "$got" = "$want" ]; then
    pass=$((pass + 1))
    printf 'ok  %s\n' "$name"
  else
    fail=$((fail + 1))
    printf 'FAIL %s\n  want: [%s]\n  got:  [%s]\n' "$name" "$want" "$got" >&2
  fi
}

assert_ok() {
  name=$1
  pass=$((pass + 1))
  printf 'ok  %s\n' "$name"
}

kv() {
  printf '%s\n' "$1" | awk -F= -v k="$2" '$1 == k { print substr($0, index($0, "=") + 1); exit }'
}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# --- syntax ---------------------------------------------------------------

if bash -n "$MEM"; then
  assert_ok "bash -n mem.sh"
else
  fail=$((fail + 1))
  echo "FAIL bash -n mem.sh" >&2
fi

forbidden=$(grep -nE \
  'declare[[:space:]]+-A|typeset[[:space:]]+-A|(^|[^[:alnum:]_])(mapfile|readarray|coproc)([^[:alnum:]_]|$)|\$\{[^}]+,,|\$\{[^}]+\^\^|\|&' \
  "$MEM" || true)
if [ -z "$forbidden" ]; then
  assert_ok "no bash 4 syntax"
else
  fail=$((fail + 1))
  printf 'FAIL no bash 4 syntax\n%s\n' "$forbidden" >&2
fi

ec=0
bash "$MEM" >/dev/null 2>&1 || ec=$?
assert_eq "usage exits 2" "2" "$ec"

check_to_bytes() {
  got=$(bash "$MEM" --to-bytes "$1" ${2+"$2"} 2>/dev/null || true)
  assert_eq "to-bytes ${1} ${2:-<bare>}" "$3" "$got"
}
check_to_bytes 12 B 12
check_to_bytes 12 "" 12
got=$(bash "$MEM" --to-bytes 12 2>/dev/null || true)
assert_eq "to-bytes omitted unit" "12" "$got"
check_to_bytes 12 KiB 12288
check_to_bytes 12 kB 12288
check_to_bytes 12 KB 12288
check_to_bytes 12 MiB 12582912
check_to_bytes 12 MB 12582912
check_to_bytes 12 GiB 12884901888
check_to_bytes 12 GB 12884901888
bout=$tmp/to-bytes.out
xerr=$(bash "$MEM" --to-bytes 12 XB 2>&1 >"$bout" || true)
assert_eq "to-bytes unknown unit stdout" "0" "$(cat "$bout")"
case "$xerr" in
  *unknown\ unit*) assert_ok "to-bytes unknown unit warns" ;;
  *)
    fail=$((fail + 1))
    echo "FAIL to-bytes unknown unit warns" >&2
    ;;
esac

# --- Darwin stubs ---------------------------------------------------------

write_darwin_stubs() {
  dir=$1
  wired=$2
  ioreg_body=$3
  mkdir -p "$dir"
  cat > "$dir/uname" << 'EOF'
#!/bin/sh
echo Darwin
EOF
  cat > "$dir/ioreg" << EOF
#!/bin/sh
cat << 'BODY'
${ioreg_body}
BODY
EOF
  cat > "$dir/vm_stat" << 'EOF'
#!/bin/sh
cat << 'BODY'
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                824512.
Pages active:                              310221.
Pages inactive:                            301122.
Pageins:                                  2291844.
Pageouts:                                    16.
Swapins:                                      3.
Swapouts:                                     4.
BODY
EOF
  cat > "$dir/ps" << 'EOF'
#!/bin/sh
if [ "$1" = "-ax" ]; then
  # PPID of this mock is mem.sh, so this line must be ignored.
  echo "$PPID 999999 bash mem.sh omlx-server"
  echo "4242 19398656 /opt/homebrew/bin/omlx-server"
  echo "4242 19398656 /opt/homebrew/bin/omlx-server"
  echo "7 1024 /usr/sbin/WindowServer"
  exit 0
fi
pid=
prev=
for a in "$@"; do
  if [ "$prev" = "-p" ]; then
    pid=$a
  fi
  prev=$a
done
case "$pid" in
  4242) echo "19398656" ;;
  7) echo "1024" ;;
esac
exit 0
EOF
  case "$wired" in
    number)
      cat > "$dir/sysctl" << 'EOF'
#!/bin/sh
if [ "$1" = "-n" ] && [ "$2" = "iogpu.wired_limit_mb" ]; then
  echo 92160
  exit 0
fi
echo "sysctl: unknown oid" >&2
exit 1
EOF
      ;;
    zero)
      cat > "$dir/sysctl" << 'EOF'
#!/bin/sh
if [ "$1" = "-n" ] && [ "$2" = "iogpu.wired_limit_mb" ]; then
  echo 0
  exit 0
fi
exit 1
EOF
      ;;
    fail)
      cat > "$dir/sysctl" << 'EOF'
#!/bin/sh
echo "sysctl: unknown oid 'iogpu.wired_limit_mb'" >&2
exit 1
EOF
      ;;
  esac
  chmod +x "$dir/uname" "$dir/ioreg" "$dir/vm_stat" "$dir/ps" "$dir/sysctl"
}

run_d() {
  stub=$1
  shift
  PATH="$stub:$ORIG_PATH" bash "$MEM" "$@"
}

IOREG_16='| |   "PerformanceStatistics" = {"Alloc system memory"=4294967296,"In use system memory"=17179869184,"Tiler Allocations"=0}'
IOREG_TWO='"In use system memory"=1000
"PerformanceStatistics" = {"In use system memory" = 2500}'

metal_b=17179869184
rss_4242_b=19864223744
rss_7_b=1048576
wired_b=96636764160

stub=$tmp/darwin
write_darwin_stubs "$stub" number "$IOREG_16"

rep=$(run_d "$stub" --report 4242)
assert_eq "darwin metal bytes" "$metal_b" "$(kv "$rep" metal_in_use_bytes)"
assert_eq "darwin metal human" "16.00 GiB" "$(kv "$rep" metal_in_use)"
assert_eq "darwin pid rss bytes" "$rss_4242_b" "$(kv "$rep" rss_bytes)"
assert_eq "darwin pid rss human" "18.50 GiB" "$(kv "$rep" rss)"
assert_eq "darwin wired mb" "92160" "$(kv "$rep" wired_limit_mb)"
assert_eq "darwin wired bytes" "$wired_b" "$(kv "$rep" wired_limit_bytes)"
assert_eq "darwin wired human" "90.00 GiB" "$(kv "$rep" wired_limit)"
assert_eq "darwin page size" "16384" "$(kv "$rep" page_size)"
assert_eq "darwin pageouts" "16" "$(kv "$rep" pageouts)"
assert_eq "darwin pageouts bytes" "262144" "$(kv "$rep" pageouts_bytes)"
assert_eq "darwin swapouts" "4" "$(kv "$rep" swapouts)"
assert_eq "darwin swapouts bytes" "65536" "$(kv "$rep" swapouts_bytes)"
assert_eq "darwin pid footprint bytes" "$rss_4242_b" "$(kv "$rep" footprint_bytes)"
assert_eq "darwin pid footprint human" "18.50 GiB" "$(kv "$rep" footprint)"

plain=$(run_d "$stub" 4242 2>/dev/null)
assert_eq "darwin default stdout is rss bytes" "$rss_4242_b" "$plain"
err=$(run_d "$stub" 4242 2>&1 >/dev/null)
assert_eq "darwin stderr summary" \
  "metal_in_use=16.00 GiB rss=18.50 GiB wired_limit_mb=92160 pageouts=16 swapouts=4 footprint=18.50 GiB" \
  "$err"

rep=$(run_d "$stub" --report metal)
assert_eq "darwin metal target footprint" "$metal_b" "$(kv "$rep" footprint_bytes)"
assert_eq "darwin metal target still reports inference rss" "$rss_4242_b" "$(kv "$rep" rss_bytes)"
plain=$(run_d "$stub" metal 2>/dev/null)
assert_eq "darwin metal default stdout" "$metal_b" "$plain"

rep=$(run_d "$stub" --report inference)
assert_eq "darwin inference rss deduped" "$rss_4242_b" "$(kv "$rep" rss_bytes)"
assert_eq "darwin inference footprint" "$rss_4242_b" "$(kv "$rep" footprint_bytes)"

rep=$(run_d "$stub" --report omlx-server)
assert_eq "darwin pattern rss" "$rss_4242_b" "$(kv "$rep" rss_bytes)"

rep=$(run_d "$stub" --report 7 unified)
assert_eq "darwin unified uses metal when it is larger" "$metal_b" "$(kv "$rep" footprint_bytes)"
assert_eq "darwin unified keeps small rss" "$rss_7_b" "$(kv "$rep" rss_bytes)"
plain=$(run_d "$stub" 7 unified 2>/dev/null)
assert_eq "darwin unified default stdout" "$metal_b" "$plain"

rep=$(run_d "$stub" --report 4242 unified)
assert_eq "darwin unified keeps larger rss" "$rss_4242_b" "$(kv "$rep" footprint_bytes)"

rep=$(run_d "$stub" --report no-such-server)
assert_eq "darwin missing pattern rss" "0" "$(kv "$rep" rss_bytes)"
assert_eq "darwin missing pattern footprint is rss" "0" "$(kv "$rep" footprint_bytes)"
rep=$(run_d "$stub" --report no-such-server unified)
assert_eq "darwin missing pattern unified footprint is metal" "$metal_b" "$(kv "$rep" footprint_bytes)"

rep=$(run_d "$stub" --report --pid 4242,7)
assert_eq "darwin --pid sums rss" "$((rss_4242_b + rss_7_b))" "$(kv "$rep" rss_bytes)"

stub0=$tmp/darwin-zero
write_darwin_stubs "$stub0" zero "$IOREG_16"
rep=$(run_d "$stub0" --report 4242)
assert_eq "darwin wired 0 mb" "0" "$(kv "$rep" wired_limit_mb)"
assert_eq "darwin wired 0 bytes" "0" "$(kv "$rep" wired_limit_bytes)"
assert_eq "darwin wired 0 human" "0" "$(kv "$rep" wired_limit)"
assert_eq "darwin wired 0 still reports rss" "$rss_4242_b" "$(kv "$rep" footprint_bytes)"

stubf=$tmp/darwin-fail
write_darwin_stubs "$stubf" fail "$IOREG_16"
rep=$(run_d "$stubf" --report 4242)
assert_eq "darwin wired unavailable mb" "unavailable" "$(kv "$rep" wired_limit_mb)"
assert_eq "darwin wired unavailable bytes" "0" "$(kv "$rep" wired_limit_bytes)"
assert_eq "darwin wired unavailable human" "unavailable" "$(kv "$rep" wired_limit)"
assert_eq "darwin wired unavailable still reports rss" "$rss_4242_b" "$(kv "$rep" footprint_bytes)"

stub2=$tmp/darwin-two
write_darwin_stubs "$stub2" number "$IOREG_TWO"
rep=$(run_d "$stub2" --report metal)
assert_eq "darwin sums every in-use value" "3500" "$(kv "$rep" metal_in_use_bytes)"
assert_eq "darwin multi-device human" "3.42 KiB" "$(kv "$rep" metal_in_use)"

# --- Linux DRM ------------------------------------------------------------

write_fd() {
  root=$1
  pid=$2
  fd=$3
  mkdir -p "$root/$pid/fdinfo"
  shift 3
  printf '%s\n' "$@" > "$root/$pid/fdinfo/$fd"
}

proc=$tmp/proc
write_fd "$proc" 10 0 \
  "pos:	99999" \
  "drm-client-id:	1" \
  "drm-resident-system:	4096 B" \
  "drm-resident-vram0:	2 KiB" \
  "drm-resident-gtt:	3 MiB" \
  "drm-resident-stolen:	1 GiB"
write_fd "$proc" 10 1 \
  "pos:	0" \
  "flags:	0"
write_fd "$proc" 11 0 \
  "drm-client-id:	1" \
  "drm-resident-system:	4096 B" \
  "drm-resident-vram0:	2 KiB" \
  "drm-resident-gtt:	3 MiB" \
  "drm-resident-stolen:	1 GiB"
write_fd "$proc" 12 0 \
  "drm-client-id:	2" \
  "drm-resident-system:	512 B" \
  "drm-resident-vram0:	4 KiB" \
  "drm-resident-gtt:	5 MiB" \
  "drm-resident-stolen:	2 GiB" \
  "drm-resident-cpu:	100"
write_fd "$proc" 13 0 \
  "drm-client-id:	11" \
  "drm-resident-system:	8 B"

c1=$((4096 + 2 * 1024 + 3 * 1048576 + 1 * 1073741824))
c2=$((512 + 4 * 1024 + 5 * 1048576 + 2 * 1073741824 + 100))
mixed=$((c1 + c2 + 8))
# The old probe multiplied every second field by 1024 and ignored the unit.
as_kib=$(((4096 + 2 + 3 + 1 + 512 + 4 + 5 + 2 + 100 + 8) * 1024))
got=$(PROC_ROOT="$proc" bash "$MEM" --pid 10,11,12,13 unified)
assert_eq "linux mixed drm units" "$mixed" "$got"
if [ "$got" != "$as_kib" ]; then
  assert_ok "linux mixed units are not the old KiB reading"
else
  fail=$((fail + 1))
  echo "FAIL linux mixed units are not the old KiB reading" >&2
fi

mib_root=$tmp/proc-mib
write_fd "$mib_root" 20 0 \
  "drm-client-id:	3" \
  "drm-resident-system:	30720 MiB"
mib_want=$((30720 * 1048576))
mib_wrong=$((30720 * 1024))
got=$(PROC_ROOT="$mib_root" bash "$MEM" --pid 20 unified)
assert_eq "linux 30720 MiB is 30 GiB" "$mib_want" "$got"
if [ "$got" != "$mib_wrong" ]; then
  assert_ok "linux MiB is not counted as KiB"
else
  fail=$((fail + 1))
  echo "FAIL linux MiB is not counted as KiB" >&2
fi
rep=$(PROC_ROOT="$mib_root" bash "$MEM" --report --pid 20 unified)
assert_eq "linux report bytes" "$mib_want" "$(kv "$rep" footprint_bytes)"
assert_eq "linux report human" "30.00 GiB" "$(kv "$rep" footprint)"
assert_eq "linux report gpu" "$mib_want" "$(kv "$rep" gpu_bytes)"

anon_root=$tmp/proc-anon
write_fd "$anon_root" 30 0 \
  "drm-client-id:	4" \
  "drm-resident-system:	1 KiB"
mkdir -p "$anon_root/30"
printf 'Name:\tomlx\nRssAnon:\t2048 kB\n' > "$anon_root/30/status"
anon_want=$((1024 + 2048 * 1024))
got=$(PROC_ROOT="$anon_root" bash "$MEM" --pid 30 unified)
assert_eq "linux drm plus RssAnon" "$anon_want" "$got"

empty=$tmp/proc-empty
mkdir -p "$empty"
got=$(PROC_ROOT="$empty" bash "$MEM" --pid 99 unified)
assert_eq "linux missing fdinfo is 0" "0" "$got"

bad=$tmp/proc-bad
write_fd "$bad" 9 0 \
  "drm-client-id:	9" \
  "drm-resident-system:	1 B" \
  "drm-resident-vram0:	7 XB"
berr=$tmp/bad.err
got=$(PROC_ROOT="$bad" bash "$MEM" --pid 9 unified 2>"$berr")
assert_eq "linux unknown drm unit contributes 0" "1" "$got"
case "$(cat "$berr")" in
  *'unknown unit'*) assert_ok "linux unknown drm unit warns" ;;
  *)
    fail=$((fail + 1))
    echo "FAIL linux unknown drm unit warns" >&2
    ;;
esac

printf 'passed %s failed %s\n' "$pass" "$fail"
[ "$fail" -eq 0 ]
