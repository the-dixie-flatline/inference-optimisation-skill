#!/usr/bin/env bash
# Mocked unit tests for mem.sh. Bash 3.2 compatible: no associative arrays,
# no mapfile/readarray, and no bash 4 parameter expansion.
# Linux cases stub uname to print Linux and keep PATH off /usr/sbin, so the
# same file passes when the host uname is Darwin.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MEM="$ROOT/skills/inference-optimisation/scripts/mem.sh"
BASH_BIN=$(command -v bash)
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

assert_in() {
  name=$1
  needle=$2
  hay=$3
  case "$hay" in
    *"$needle"*) assert_ok "$name" ;;
    *)
      fail=$((fail + 1))
      printf 'FAIL %s\n  missing: [%s]\n  in: [%s]\n' "$name" "$needle" "$hay" >&2
      ;;
  esac
}

assert_not_in() {
  name=$1
  needle=$2
  hay=$3
  case "$hay" in
    *"$needle"*)
      fail=$((fail + 1))
      printf 'FAIL %s\n  unexpected: [%s]\n  in: [%s]\n' "$name" "$needle" "$hay" >&2
      ;;
    *) assert_ok "$name" ;;
  esac
}

kv() {
  printf '%s\n' "$1" | awk -F= -v k="$2" '$1 == k { print substr($0, index($0, "=") + 1); exit }'
}

has_line() {
  printf '%s\n' "$1" | awk -v want="$2" '$0 == want { found = 1; exit } END { exit !found }'
}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
errf=$tmp/err
uname_log=$tmp/uname.log
: >"$uname_log"

# Fixture pids must not be this shell or its parent: mem.sh skips those.
for collided in 4242 7 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 77961 20 10 11; do
  if [ "$collided" = "$$" ] || [ "$collided" = "$PPID" ]; then
    echo "fixture pid $collided collided with the test shell" >&2
    exit 1
  fi
done

toolbin=$tmp/toolbin
mkdir -p "$toolbin"
for t in awk mktemp tr rm head tail ls cat; do
  src=$(PATH="$ORIG_PATH" command -v "$t" || true)
  if [ -z "$src" ]; then
    echo "missing host tool $t" >&2
    exit 1
  fi
  ln -sf "$src" "$toolbin/$t"
done

# env NAME=value /abs/bash mem.sh args...
# Absolute bash so the restricted PATH does not hide the interpreter.
run() {
  cap_ec=0
  cap_out=$(env "$@" 2>"$errf") || cap_ec=$?
  cap_err=$(cat "$errf")
}

# --- stubs ----------------------------------------------------------------

dstub=$tmp/dstub
lstub=$tmp/lstub
lnv=$tmp/lnv
ldocker=$tmp/ldocker
mkdir -p "$dstub" "$lstub" "$lnv" "$ldocker"

cat >"$dstub/uname" << EOF
#!/bin/sh
echo Darwin >> "$uname_log"
printf '%s\n' Darwin
EOF
cat >"$lstub/uname" << EOF
#!/bin/sh
echo Linux >> "$uname_log"
printf '%s\n' Linux
EOF
cp "$lstub/uname" "$lnv/uname"
cp "$lstub/uname" "$ldocker/uname"

cat >"$dstub/ioreg" << 'EOF'
#!/bin/sh
prev=
ok=0
for a in "$@"; do
  if [ "$prev" = "-d" ] && [ "$a" = "1" ]; then
    ok=1
  fi
  prev=$a
done
if [ "$ok" != 1 ]; then
  echo "ioreg stub: refusing without -d 1" >&2
  exit 1
fi
if [ "${IOREG_EXIT:-0}" != 0 ]; then
  echo "ioreg stub: forced failure" >&2
  exit "$IOREG_EXIT"
fi
cat "$IOREG_FILE"
EOF

cat >"$dstub/ps" << 'EOF'
#!/bin/sh
if [ "$1" = "-ax" ] && [ "$2" = "-o" ] && [ "$3" = "pid=,rss=,command=" ]; then
  cat "$PS_FILE"
  exit $?
fi
if [ "$1" = "-o" ] && [ "$2" = "rss=" ] && [ "$3" = "-p" ]; then
  awk -v p="$4" '$1 == p { print $2; found = 1; exit } END { if (!found) exit 1 }' "$PS_FILE"
  exit $?
fi
echo "ps stub: unexpected invocation: $*" >&2
exit 1
EOF

cat >"$dstub/sysctl" << 'EOF'
#!/bin/sh
if [ "$1" != "-n" ]; then
  echo "sysctl stub: expected -n" >&2
  exit 1
fi
case "$2" in
  iogpu.wired_limit_mb)
    if [ "${WIRED_EXIT:-0}" != 0 ]; then
      exit "$WIRED_EXIT"
    fi
    printf '%s\n' "${WIRED_VALUE-}"
    ;;
  vm.swapusage)
    if [ "${SWAP_EXIT:-0}" != 0 ]; then
      exit "$SWAP_EXIT"
    fi
    printf '%s\n' "${SWAP_VALUE-}"
    ;;
  *)
    echo "sysctl stub: unknown key $2" >&2
    exit 1
    ;;
esac
EOF

cat >"$dstub/vm_stat" << 'EOF'
#!/bin/sh
if [ -n "${VMSTAT_FILE:-}" ]; then
  cat "$VMSTAT_FILE"
else
  exit 1
fi
EOF

cat >"$lnv/nvidia-smi" << 'EOF'
#!/bin/sh
if [ "${NVIDIA_EXIT:-0}" != 0 ]; then
  exit "$NVIDIA_EXIT"
fi
if [ -n "${NVIDIA_FILE:-}" ] && [ -f "$NVIDIA_FILE" ]; then
  cat "$NVIDIA_FILE"
fi
exit 0
EOF

cat >"$ldocker/docker" << 'EOF'
#!/bin/sh
case "$1" in
  top)
    echo PID
    if [ "${DOCKER_EMPTY:-0}" = 1 ]; then
      exit 0
    fi
    for p in ${DOCKER_PIDS:-}; do
      echo "$p"
    done
    ;;
  inspect)
    if [ -n "${DOCKER_ID:-}" ]; then
      printf '%s\n' "$DOCKER_ID"
      exit 0
    fi
    exit 1
    ;;
  *)
    exit 1
    ;;
esac
EOF

chmod +x "$dstub"/* "$lstub"/* "$lnv"/* "$ldocker"/*

DPATH="$dstub:$toolbin"
LPATH="$lstub:$toolbin"
NVPATH="$lnv:$toolbin"
DOCKPATH="$ldocker:$lstub:$toolbin"

# Real M4 Max ioreg text (PerformanceStatistics + the IOReport channel string).
# The channel id 6442450945 sits next to "In use system memory" and is not bytes.
cat >"$tmp/ioreg-idle" << 'EOF'
"PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=35785506816,"Tiler Utilization %"=5,"recoveryCount"=0,"lastRecoveryTime"=0,"Renderer Utilization %"=12,"TiledSceneBytes"=1605632,"Device Utilization %"=12,"SplitSceneCount"=0,"Allocated PB Size"=240123904,"In use system memory"=2092728320}
"IOReportChannels"=((1,6442450945,"Alloc system memory"),(2,6442450945,"In use system memory"),(3,6442450945,"GPU Restart Count"),(4,6442450945,"In use system memory (driver)"),(5,6442450945,"Last GPU Restart"))
EOF
cat >"$tmp/ioreg-infer" << 'EOF'
"PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=35588472832,"Tiler Utilization %"=40,"recoveryCount"=0,"lastRecoveryTime"=0,"Renderer Utilization %"=50,"TiledSceneBytes"=1605632,"Device Utilization %"=50,"SplitSceneCount"=0,"Allocated PB Size"=240123904,"In use system memory"=22122299392}
"IOReportChannels"=((1,6442450945,"Alloc system memory"),(2,6442450945,"In use system memory"),(3,6442450945,"GPU Restart Count"),(4,6442450945,"In use system memory (driver)"),(5,6442450945,"Last GPU Restart"))
EOF
cat >"$tmp/ioreg-h1" << 'EOF'
"PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=6117801984,"In use system memory"=2968010752}
"IOReportChannels"=((2,6442450945,"In use system memory"))
EOF
cat >"$tmp/ioreg-twonode" << 'EOF'
"PerformanceStatistics" = {"In use system memory"=1000,"Alloc system memory"=10}
"PerformanceStatistics" = {"In use system memory"=2500,"Alloc system memory"=50}
"IOReportChannels"=((2,6442450945,"In use system memory"),(1,6442450945,"Alloc system memory"))
EOF
cat >"$tmp/ioreg-dup" << 'EOF'
"PerformanceStatistics" = {"In use system memory"=2968010752}
"PerformanceStatistics" = {"In use system memory"=2968010752}
EOF
cat >"$tmp/ioreg-spaced" << 'EOF'
"In use system memory" = 96636764160
EOF
cat >"$tmp/ioreg-zero" << 'EOF'
"In use system memory" = 0
"Alloc system memory"=35785506816
"IOReportChannels"=((2,6442450945,"In use system memory"))
EOF
cat >"$tmp/ioreg-alloc" << 'EOF'
"PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=6117801984}
EOF
cat >"$tmp/ioreg-driver" << 'EOF'
"In use system memory (driver)"=0
EOF
cat >"$tmp/ioreg-channel" << 'EOF'
"IOReportChannels"=((1,6442450945,"Alloc system memory"),(2,6442450945,"In use system memory"),(4,6442450945,"In use system memory (driver)"))
EOF
cat >"$tmp/ioreg-neither" << 'EOF'
"Device Utilization %"=12
EOF

# Padded ps snapshot. Duplicate pid 4242 must count once. rg, clang, tail, and
# the mem.sh command line must not count. Basename omlx is not omlx-server.
cat >"$tmp/ps-match" << 'EOF'
     1 999999 bash mem.sh omlx-server
  4242 19398656 /opt/homebrew/bin/omlx-server
  4242 99999 /opt/homebrew/bin/omlx-server
     7 512 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer -daemon
   100 32768 /opt/homebrew/bin/omlx serve
   101 100 rg omlx-server
   102 5000 clang -c /tmp/llama-server/build.ninja
   103 8000 python3.11 -m mlx_lm.server
   104 9000 /usr/bin/python3 -m vllm_mlx
   105 50 tail -f /Users/x/.omlx/logs/omlx.log
   106 7000 python3 -m mlx_vlm.server
   107 1111 python3 -c print
   108 2222 python3 -m mlx_vlm_extra.server
   109 3000 uv run mlx_vlm.server --port 8080
   110 3100 /Users/x/.venv/bin/mlx_vlm.server
   111 3200 /Users/x/.venv/bin/mlx_vlm.generate
   112 3300 /Users/x/Python.framework/Versions/3.12/bin/Python -m mlx_vlm.server
   113 4000 tail -f /tmp/mlx_vlm.log
   114 4100 uv run python -c import mlx_vlm
   115 4200 uv run --with mlx_vlm python -c print(1)
   116 4300 uvx mlx_vlm.server --port 8080
   117 4400 uvx --from mlx_vlm mlx_vlm.server
   118 4500 uvx --from mlx_vlm python -c print
EOF
printf '%s\n' '77961 19417952 omlx-server   ' >"$tmp/ps-live"

# vm_stat shape from the M4 Max sample (page size 16384, Pageouts 5327, Swapouts 16).
cat >"$tmp/vm-live" << 'EOF'
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   998495.
Pages wired down:                             540653.
"Translation faults":                     8994801300.
Pageouts:                                       5327.
Swapins:                                           0.
Swapouts:                                         16.
EOF
cat >"$tmp/vm-comma" << 'EOF'
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pageouts:                               200000.
Swapouts:                             2,291,844.
EOF

SWAP_LIVE='total = 1024.00M  used = 0.25M  free = 1023.75M  (encrypted)'

RSS_4242=$((19398656 * 1024))
RSS_LIVE=$((19417952 * 1024))
RSS_OMLX=$((32768 * 1024))
RSS_MLX_LM=$((8000 * 1024))
RSS_MLX_VLM=$(((7000 + 3000 + 3100 + 3200 + 3300 + 4300 + 4400) * 1024))
RSS_VLLM=$((9000 * 1024))
RSS_WIN=$((512 * 1024))
RSS_INFER=$(((19398656 + 32768 + 8000 + 9000 + 7000 + 3000 + 3100 + 3200 + 3300 + 4300 + 4400) * 1024))
RSS_TWO=$(((19398656 + 512) * 1024))
PAGEOUTS_LIVE=$((5327 * 16384))
SWAPOUTS_LIVE=$((16 * 16384))
PAGEOUTS_COMMA=$((200000 * 16384))
SWAPOUTS_COMMA=$((2291844 * 16384))
WIRED_90=$((92160 * 1048576))
IN_USE_IDLE=2092728320
ALLOC_IDLE=35785506816
IN_USE_INFER=22122299392
ALLOC_INFER=35588472832
IN_USE_H1=2968010752
CHANNEL=6442450945

# --- syntax and usage -----------------------------------------------------

if "$BASH_BIN" -n "$MEM"; then
  assert_ok "bash -n mem.sh"
else
  fail=$((fail + 1))
  echo "FAIL bash -n mem.sh" >&2
fi

forbidden=$(grep -nE \
  'declare[[:space:]]+-A|typeset[[:space:]]+-A|(^|[^[:alnum:]_])(mapfile|readarray|coproc)([^[:alnum:]_]|$)|\$\{[^}]+,,|\$\{[^}]+\^\^|\|&|<<<|(^|[^[:alnum:]_])read[[:space:]]+-a' \
  "$MEM" || true)
if [ -z "$forbidden" ]; then
  assert_ok "bash 3.2 compatible syntax"
else
  fail=$((fail + 1))
  printf 'FAIL bash 3.2 compatible syntax\n%s\n' "$forbidden" >&2
fi

if grep -q 'ioreg -r -d 1 -c IOAccelerator' "$MEM"; then
  assert_ok "ioreg is invoked with -d 1"
else
  fail=$((fail + 1))
  echo "FAIL ioreg is invoked with -d 1" >&2
fi

if grep -qx 'omlx' "$MEM"; then
  assert_ok "inference patterns include basename omlx"
else
  fail=$((fail + 1))
  echo "FAIL inference patterns include basename omlx" >&2
fi

assert_in "header says auto is per-process RSS" "auto" "$(sed -n '1,40p' "$MEM")"
assert_in "header warns metal includes other clients" "WindowServer" "$(sed -n '1,40p' "$MEM")"

run "$BASH_BIN" "$MEM"
assert_eq "usage exits 2" "2" "$cap_ec"
assert_eq "usage prints nothing on stdout" "" "$cap_out"

run "$BASH_BIN" "$MEM" --nope
assert_eq "unknown option exits 2" "2" "$cap_ec"

run "$BASH_BIN" "$MEM" --report
assert_eq "report without target exits 2" "2" "$cap_ec"

run "$BASH_BIN" "$MEM" --pid
assert_eq "pid without value exits 2" "2" "$cap_ec"

run "$BASH_BIN" "$MEM" omlx-server auto extra
assert_eq "too many args exits 2" "2" "$cap_ec"

# --to-bytes. Bad input exits 2 and does not print a successful 0.
check_to_bytes() {
  cap_ec=0
  cap_out=$("$BASH_BIN" "$MEM" --to-bytes "$1" ${2+"$2"} 2>"$errf") || cap_ec=$?
  cap_err=$(cat "$errf")
  assert_eq "to-bytes ${1} ${2:-<bare>} exit" "0" "$cap_ec"
  assert_eq "to-bytes ${1} ${2:-<bare>}" "$3" "$cap_out"
}
check_to_bytes 12 B 12
check_to_bytes 12 "" 12
cap_ec=0
cap_out=$("$BASH_BIN" "$MEM" --to-bytes 12 2>"$errf") || cap_ec=$?
assert_eq "to-bytes omitted unit exit" "0" "$cap_ec"
assert_eq "to-bytes omitted unit" "12" "$cap_out"
check_to_bytes 0 B 0
check_to_bytes 12 KiB 12288
check_to_bytes 12 kB 12288
check_to_bytes 12 KB 12288
check_to_bytes 12 MiB 12582912
check_to_bytes 12 MB 12582912
check_to_bytes 12 GiB 12884901888
check_to_bytes 12 GB 12884901888
check_to_bytes 90 GiB "$WIRED_90"

bad_to_bytes() {
  cap_ec=0
  cap_out=$("$BASH_BIN" "$MEM" --to-bytes "$@" 2>"$errf") || cap_ec=$?
  cap_err=$(cat "$errf")
  assert_eq "to-bytes $* exit" "2" "$cap_ec"
  assert_eq "to-bytes $* stdout empty" "" "$cap_out"
}
bad_to_bytes 1.5
bad_to_bytes 1.5 MiB
bad_to_bytes 12 XB
bad_to_bytes -1
assert_in "to-bytes 1.5 says bad size" "bad size" "$cap_err"
cap_ec=0
cap_out=$("$BASH_BIN" "$MEM" --to-bytes 12 XB 2>"$errf") || cap_ec=$?
cap_err=$(cat "$errf")
assert_in "to-bytes unknown unit names the unit" "unknown unit" "$cap_err"
assert_eq "to-bytes unknown unit still empty" "" "$cap_out"
assert_eq "to-bytes unknown unit still exit 2" "2" "$cap_ec"

# Unknown mode is rejected before uname, so a typo cannot fall through to auto.
: >"$uname_log"
run PATH="$DPATH" UNAME_LOG="$uname_log" PS_FILE="$tmp/ps-match" \
  IOREG_FILE="$tmp/ioreg-idle" "$BASH_BIN" "$MEM" --report 4242 unifed
assert_eq "unknown mode exits 2" "2" "$cap_ec"
assert_eq "unknown mode stdout empty" "" "$cap_out"
assert_in "unknown mode names itself" "unknown mode" "$cap_err"
assert_eq "unknown mode does not call uname" "" "$(cat "$uname_log")"

run PATH="$DPATH" UNAME_LOG="$uname_log" "$BASH_BIN" "$MEM" --pid 4242 metal extra
assert_eq "pid with extra arg exits 2" "2" "$cap_ec"

# --- Darwin: ground truth, RSS vs Metal -----------------------------------

reset_log() { : >"$uname_log"; }

darwin() {
  reset_log
  run PATH="$DPATH" UNAME_LOG="$uname_log" \
    PS_FILE="$tmp/ps-match" \
    IOREG_FILE="${IOREG_FILE:-$tmp/ioreg-idle}" \
    VMSTAT_FILE="${VMSTAT_FILE:-$tmp/vm-live}" \
    WIRED_VALUE="${WIRED_VALUE-92160}" \
    SWAP_VALUE="${SWAP_VALUE-$SWAP_LIVE}" \
    ${WIRED_EXIT+WIRED_EXIT="$WIRED_EXIT"} \
    ${SWAP_EXIT+SWAP_EXIT="$SWAP_EXIT"} \
    ${IOREG_EXIT+IOREG_EXIT="$IOREG_EXIT"} \
    "$BASH_BIN" "$MEM" "$@"
}

# The ${VAR+...} form above is evaluated by this shell, not by env, and an
# unset WIRED_EXIT must not trip set -u. Call darwin only after those are
# either exported or absent. Using ${WIRED_EXIT+...} when unset is safe.
# Shellcheck: the expansion is intentional.

darwin --report 4242 auto
assert_eq "darwin uname stub ran" "Darwin" "$(cat "$uname_log")"
assert_eq "idle auto exit" "0" "$cap_ec"
assert_eq "idle process rss bytes" "$RSS_4242" "$(kv "$cap_out" process_rss_bytes)"
assert_eq "idle process rss human" "18.50 GiB" "$(kv "$cap_out" process_rss)"
assert_eq "rss_bytes aliases process rss" "$RSS_4242" "$(kv "$cap_out" rss_bytes)"
assert_eq "idle metal in use bytes" "$IN_USE_IDLE" "$(kv "$cap_out" metal_in_use_bytes)"
assert_eq "idle metal in use human" "1.95 GiB" "$(kv "$cap_out" metal_in_use)"
assert_eq "idle metal alloc bytes" "$ALLOC_IDLE" "$(kv "$cap_out" metal_alloc_bytes)"
assert_eq "idle metal alloc human" "33.33 GiB" "$(kv "$cap_out" metal_alloc)"
assert_eq "idle metal status ok" "ok" "$(kv "$cap_out" metal_in_use_status)"
assert_eq "idle footprint is rss not metal" "$RSS_4242" "$(kv "$cap_out" footprint_bytes)"
assert_eq "idle footprint human" "18.50 GiB" "$(kv "$cap_out" footprint)"
assert_not_in "idle footprint is not in-use plus rss" "$((RSS_4242 + IN_USE_IDLE))" "$cap_out"
assert_not_in "channel id is not a byte count" "$((IN_USE_IDLE + CHANNEL))" "$cap_out"
assert_eq "wired mb 92160" "92160" "$(kv "$cap_out" wired_limit_mb)"
assert_eq "wired bytes 90 GiB" "$WIRED_90" "$(kv "$cap_out" wired_limit_bytes)"
assert_eq "wired human 90 GiB" "90.00 GiB" "$(kv "$cap_out" wired_limit)"
assert_eq "page size 16384" "16384" "$(kv "$cap_out" page_size)"
assert_eq "pageouts since boot" "5327" "$(kv "$cap_out" pageouts_since_boot)"
assert_eq "pageouts since boot bytes" "$PAGEOUTS_LIVE" "$(kv "$cap_out" pageouts_since_boot_bytes)"
assert_eq "swapouts since boot" "16" "$(kv "$cap_out" swapouts_since_boot)"
assert_eq "swapouts since boot bytes" "$SWAPOUTS_LIVE" "$(kv "$cap_out" swapouts_since_boot_bytes)"
assert_eq "swap used bytes" "262144" "$(kv "$cap_out" swap_used_bytes)"
assert_eq "swap used human" "256.00 KiB" "$(kv "$cap_out" swap_used)"
assert_not_in "auto stderr is not the system-metal warning" "not a per-process cap" "$cap_err"
if has_line "$cap_out" "pageouts_bytes=$PAGEOUTS_LIVE"; then
  fail=$((fail + 1))
  echo "FAIL old pageouts_bytes name still present" >&2
else
  assert_ok "pageouts are labeled since_boot"
fi

darwin 4242
assert_eq "default stdout is the rss integer" "$RSS_4242" "$cap_out"
assert_eq "default stdout exit" "0" "$cap_ec"
assert_in "default stderr keeps a one-line summary" "metal_in_use_status=ok" "$cap_err"
assert_not_in "default stderr has no system-metal warning" "not a per-process cap" "$cap_err"

IOREG_FILE=$tmp/ioreg-infer darwin 4242
assert_eq "infer auto stays on rss while metal is larger" "$RSS_4242" "$cap_out"
assert_eq "infer auto exit" "0" "$cap_ec"
IOREG_FILE=$tmp/ioreg-infer darwin --report 4242 auto
assert_eq "infer report rss" "$RSS_4242" "$(kv "$cap_out" process_rss_bytes)"
assert_eq "infer report metal" "$IN_USE_INFER" "$(kv "$cap_out" metal_in_use_bytes)"
assert_eq "infer report metal human" "20.60 GiB" "$(kv "$cap_out" metal_in_use)"
assert_eq "infer report alloc" "$ALLOC_INFER" "$(kv "$cap_out" metal_alloc_bytes)"
assert_eq "infer auto footprint is rss" "$RSS_4242" "$(kv "$cap_out" footprint_bytes)"
assert_not_in "infer auto footprint is not the sum" "$((RSS_4242 + IN_USE_INFER))" "$cap_out"
assert_not_in "infer channel id is not added" "$((IN_USE_INFER + CHANNEL))" "$cap_out"

IOREG_FILE=$tmp/ioreg-infer darwin 4242 unified
assert_eq "infer unified is system metal" "$IN_USE_INFER" "$cap_out"
assert_eq "infer unified exit" "0" "$cap_ec"
assert_in "unified warns about other Metal clients" "WindowServer" "$cap_err"
assert_in "unified warning says not a per-process cap" "not a per-process cap" "$cap_err"

IOREG_FILE=$tmp/ioreg-infer darwin 4242 metal
assert_eq "mode metal is system in-use" "$IN_USE_INFER" "$cap_out"
assert_in "mode metal warns" "WindowServer" "$cap_err"

IOREG_FILE=$tmp/ioreg-idle darwin metal
assert_eq "target metal is system in-use" "$IN_USE_IDLE" "$cap_out"
assert_eq "target metal exit" "0" "$cap_ec"

IOREG_FILE=$tmp/ioreg-idle darwin 4242 unified
assert_eq "idle unified stays on rss when rss is larger" "$RSS_4242" "$cap_out"
assert_in "idle unified still warns" "not a per-process cap" "$cap_err"

IOREG_FILE=$tmp/ioreg-h1 darwin 7
assert_eq "windowserver auto is its rss" "$RSS_WIN" "$cap_out"
IOREG_FILE=$tmp/ioreg-h1 darwin 7 unified
assert_eq "windowserver unified is system metal" "$IN_USE_H1" "$cap_out"
assert_not_in "windowserver unified is not rss plus metal" "$((IN_USE_H1 + RSS_WIN))" "$cap_out"
IOREG_FILE=$tmp/ioreg-h1 darwin srv unified
assert_eq "srv unified still returns system metal" "$IN_USE_H1" "$cap_out"
assert_eq "srv unified exit" "0" "$cap_ec"
assert_in "srv unified warns the name missed" "no process matched 'srv'" "$cap_err"

IOREG_FILE=$tmp/ioreg-h1 darwin srv
assert_eq "srv auto exit" "1" "$cap_ec"
assert_eq "srv auto stdout is not a zero sample" "error" "$cap_out"
assert_in "srv auto names the miss" "no process matched 'srv'" "$cap_err"

IOREG_FILE=$tmp/ioreg-h1 darwin --report srv
assert_eq "srv report exit" "1" "$cap_ec"
assert_in "srv report explains the miss" "no process matched 'srv'" "$cap_err"
assert_eq "srv report is not a successful 0" "0" "$(kv "$cap_out" process_rss_bytes)"
assert_not_in "srv report stdout is the field dump" "error" "$cap_out"

darwin --pid 4242
assert_eq "--pid rss" "$RSS_4242" "$cap_out"
darwin --pid 4242,7
assert_eq "--pid sums rss and not metal" "$RSS_TWO" "$cap_out"
darwin --pid 999999
assert_eq "missing pid exit" "1" "$cap_ec"
assert_eq "missing pid stdout" "error" "$cap_out"
assert_in "missing pid stderr" "no such pid" "$cap_err"

darwin omlx-server
assert_eq "omlx-server is the server rss once" "$RSS_4242" "$cap_out"
darwin omlx
assert_eq "basename omlx is omlx serve only" "$RSS_OMLX" "$cap_out"
darwin mlx_lm
assert_eq "python -m mlx_lm.server counts" "$RSS_MLX_LM" "$cap_out"
darwin mlx_vlm
assert_eq "mlx_vlm matches server, generate, uv, uvx, and Python -m" "$RSS_MLX_VLM" "$cap_out"
assert_not_in "mlx_vlm does not include mlx_vlm_extra" "$((2222 * 1024))" "$cap_out"
assert_not_in "mlx_vlm does not include python -c" "$((1111 * 1024))" "$cap_out"
assert_not_in "mlx_vlm does not include a log path" "$((4000 * 1024))" "$cap_out"
assert_not_in "uv python -c is not mlx_vlm" "$((4100 * 1024))" "$cap_out"
assert_not_in "uv --with mlx_vlm python -c is not the server" "$((4200 * 1024))" "$cap_out"
assert_not_in "uvx --from mlx_vlm python -c is not the server" "$((4500 * 1024))" "$cap_out"
darwin mlx_lm
assert_eq "mlx_lm does not match mlx_vlm.server" "$RSS_MLX_LM" "$cap_out"
darwin python
assert_eq "generic python is not a pattern" "1" "$cap_ec"
assert_eq "generic python stdout" "error" "$cap_out"
darwin vllm_mlx
assert_eq "python -m vllm_mlx counts" "$RSS_VLLM" "$cap_out"
darwin mlx
assert_eq "mlx does not match omlx-server" "1" "$cap_ec"
assert_eq "mlx stdout" "error" "$cap_out"
darwin llama-server
assert_eq "clang path is not llama-server" "1" "$cap_ec"
assert_eq "llama-server stdout" "error" "$cap_out"
darwin vllm-mlx
assert_eq "hyphen name does not match underscore module" "1" "$cap_ec"
darwin inference
assert_eq "inference rss includes omlx serve and python -m" "$RSS_INFER" "$cap_out"
assert_eq "inference exit" "0" "$cap_ec"
assert_not_in "inference does not add the python -c process" "$((1111 * 1024))" "$cap_out"

darwin omlx-server telemetry
assert_eq "telemetry exit" "0" "$cap_ec"
assert_eq "telemetry process status" "ok" "$(kv "$cap_out" process_status)"
assert_eq "telemetry rss" "$RSS_4242" "$(kv "$cap_out" rss_bytes)"
assert_eq "telemetry metal in use" "$IN_USE_IDLE" "$(kv "$cap_out" metal_in_use_bytes)"
assert_eq "telemetry swap" "262144" "$(kv "$cap_out" swap_used_bytes)"
assert_not_in "telemetry does not sum rss and metal" "$((RSS_4242 + IN_USE_IDLE))" "$cap_out"
assert_not_in "telemetry stdout is not the report dump" "footprint_bytes" "$cap_out"
assert_in "telemetry stderr says the fields are separate" "does not add them" "$cap_err"
darwin omlx-server
assert_eq "auto stdout stays the rss integer" "$RSS_4242" "$cap_out"
assert_not_in "auto stdout is not key=value" "rss_bytes" "$cap_out"

darwin srv telemetry
assert_eq "telemetry miss still exits 0" "0" "$cap_ec"
assert_eq "telemetry miss process status" "missing" "$(kv "$cap_out" process_status)"
assert_eq "telemetry miss leaves rss empty" "" "$(kv "$cap_out" rss_bytes)"
assert_eq "telemetry miss still reports metal" "$IN_USE_IDLE" "$(kv "$cap_out" metal_in_use_bytes)"
assert_in "telemetry miss warns" "no process matched 'srv'" "$cap_err"

IOREG_EXIT=1 darwin omlx-server telemetry
assert_eq "telemetry metal failure still exits 0" "0" "$cap_ec"
assert_eq "telemetry metal failure leaves in-use empty" "" "$(kv "$cap_out" metal_in_use_bytes)"
assert_eq "telemetry metal failure keeps rss" "$RSS_4242" "$(kv "$cap_out" rss_bytes)"
unset IOREG_EXIT

# Live command column is the bare basename, rss about 18.52 GiB.
reset_log
run PATH="$DPATH" UNAME_LOG="$uname_log" \
  PS_FILE="$tmp/ps-live" IOREG_FILE="$tmp/ioreg-idle" \
  VMSTAT_FILE="$tmp/vm-live" WIRED_VALUE=92160 SWAP_VALUE="$SWAP_LIVE" \
  "$BASH_BIN" "$MEM" --report omlx-server
assert_eq "live omlx-server bytes" "$RSS_LIVE" "$(kv "$cap_out" process_rss_bytes)"
assert_eq "live omlx-server human" "18.52 GiB" "$(kv "$cap_out" process_rss)"
assert_eq "live footprint bytes" "$RSS_LIVE" "$(kv "$cap_out" footprint_bytes)"

# Max across nodes, never a sum, and never the IOReport channel id.
IOREG_FILE=$tmp/ioreg-twonode darwin metal
assert_eq "two nodes take the max" "2500" "$cap_out"
assert_not_in "two nodes are not summed" "3500" "$cap_out"
IOREG_FILE=$tmp/ioreg-twonode darwin --report metal
assert_eq "two node alloc is the max" "50" "$(kv "$cap_out" metal_alloc_bytes)"
assert_not_in "channel id was not chosen as in-use" "$CHANNEL" "$(kv "$cap_out" metal_in_use_bytes)"

IOREG_FILE=$tmp/ioreg-dup darwin metal
assert_eq "duplicate counters are not doubled" "$IN_USE_H1" "$cap_out"
assert_not_in "duplicate sum is absent" "$((IN_USE_H1 * 2))" "$cap_out"

IOREG_FILE=$tmp/ioreg-spaced darwin metal
assert_eq "spaced in-use assignment parses" "96636764160" "$cap_out"

IOREG_FILE=$tmp/ioreg-zero darwin metal
assert_eq "real in-use 0 is a successful 0" "0" "$cap_out"
assert_eq "real in-use 0 exits 0" "0" "$cap_ec"
IOREG_FILE=$tmp/ioreg-zero darwin --report metal
assert_eq "real zero status" "ok" "$(kv "$cap_out" metal_in_use_status)"
assert_eq "real zero bytes field" "0" "$(kv "$cap_out" metal_in_use_bytes)"
assert_eq "real zero still reports alloc" "$ALLOC_IDLE" "$(kv "$cap_out" metal_alloc_bytes)"
if has_line "$cap_out" "metal_in_use_bytes=$CHANNEL"; then
  fail=$((fail + 1))
  echo "FAIL channel id reported as in-use" >&2
else
  assert_ok "real zero does not adopt the channel id"
fi

IOREG_FILE=$tmp/ioreg-alloc darwin metal
assert_eq "alloc fallback footprint" "6117801984" "$cap_out"
assert_eq "alloc fallback exit" "0" "$cap_ec"
assert_in "alloc fallback says which key" "Alloc system memory" "$cap_err"
IOREG_FILE=$tmp/ioreg-alloc darwin --report metal
assert_eq "alloc fallback status" "alloc_fallback" "$(kv "$cap_out" metal_in_use_status)"
assert_eq "alloc fallback leaves in-use empty" "" "$(kv "$cap_out" metal_in_use_bytes)"
assert_eq "alloc fallback alloc bytes" "6117801984" "$(kv "$cap_out" metal_alloc_bytes)"
assert_eq "driver key is not in-use 0" "alloc_fallback" "$(kv "$cap_out" metal_in_use_status)"
if has_line "$cap_out" "metal_in_use_bytes=0"; then
  fail=$((fail + 1))
  echo "FAIL driver key counted as in-use 0" >&2
else
  assert_ok "driver key is not an in-use value"
fi

IOREG_FILE=$tmp/ioreg-driver darwin metal
assert_eq "driver alone exits non-zero" "1" "$cap_ec"
assert_eq "driver alone stdout" "error" "$cap_out"
assert_in "driver alone says neither key" "neither" "$cap_err"

IOREG_FILE=$tmp/ioreg-channel darwin metal
assert_eq "channel string alone exits non-zero" "1" "$cap_ec"
assert_eq "channel string alone is not a byte count" "error" "$cap_out"

IOREG_FILE=$tmp/ioreg-neither darwin metal
assert_eq "neither key exits non-zero" "1" "$cap_ec"
assert_eq "neither key stdout" "error" "$cap_out"

IOREG_EXIT=9 darwin metal
assert_eq "ioreg failure exits non-zero" "1" "$cap_ec"
assert_eq "ioreg failure stdout" "error" "$cap_out"
assert_in "ioreg failure stderr" "ioreg failed" "$cap_err"
unset IOREG_EXIT

mkdir -p "$tmp/dmiss"
cp "$dstub/uname" "$dstub/ps" "$dstub/sysctl" "$dstub/vm_stat" "$tmp/dmiss/"
reset_log
run PATH="$tmp/dmiss:$toolbin" UNAME_LOG="$uname_log" \
  PS_FILE="$tmp/ps-match" VMSTAT_FILE="$tmp/vm-live" \
  WIRED_VALUE=92160 SWAP_VALUE="$SWAP_LIVE" \
  "$BASH_BIN" "$MEM" metal
assert_eq "missing ioreg metal exit" "1" "$cap_ec"
assert_eq "missing ioreg metal stdout" "error" "$cap_out"
assert_in "missing ioreg metal stderr" "ioreg not found" "$cap_err"

run PATH="$tmp/dmiss:$toolbin" UNAME_LOG="$uname_log" \
  PS_FILE="$tmp/ps-match" VMSTAT_FILE="$tmp/vm-live" \
  WIRED_VALUE=92160 SWAP_VALUE="$SWAP_LIVE" \
  "$BASH_BIN" "$MEM" --report omlx-server
assert_eq "missing ioreg auto still returns rss" "0" "$cap_ec"
assert_eq "missing ioreg auto footprint" "$RSS_4242" "$(kv "$cap_out" footprint_bytes)"
assert_eq "missing ioreg auto status" "failed" "$(kv "$cap_out" metal_in_use_status)"
assert_eq "missing ioreg auto in-use empty" "" "$(kv "$cap_out" metal_in_use_bytes)"
assert_in "missing ioreg auto explains" "Metal probe failed" "$cap_err"
if has_line "$cap_out" "metal_in_use_bytes=0"; then
  fail=$((fail + 1))
  echo "FAIL missing ioreg reported as 0 bytes" >&2
else
  assert_ok "missing ioreg is not metal_in_use_bytes=0"
fi

# wired_limit 0 is the default policy, not a 0-byte ceiling.
WIRED_VALUE=0 darwin --report 4242
assert_eq "wired 0 human" "default" "$(kv "$cap_out" wired_limit)"
assert_eq "wired 0 mb field" "0" "$(kv "$cap_out" wired_limit_mb)"
assert_eq "wired 0 bytes empty" "" "$(kv "$cap_out" wired_limit_bytes)"
if has_line "$cap_out" "wired_limit_bytes=0"; then
  fail=$((fail + 1))
  echo "FAIL wired 0 stored as a 0-byte cap" >&2
else
  assert_ok "wired 0 is not wired_limit_bytes=0"
fi
unset WIRED_VALUE

WIRED_VALUE= darwin --report 4242
assert_eq "wired empty human" "unavailable" "$(kv "$cap_out" wired_limit)"
assert_eq "wired empty bytes" "" "$(kv "$cap_out" wired_limit_bytes)"
unset WIRED_VALUE

WIRED_VALUE=-1 darwin --report 4242
assert_eq "wired -1 human" "unavailable" "$(kv "$cap_out" wired_limit)"
assert_eq "wired -1 bytes" "" "$(kv "$cap_out" wired_limit_bytes)"
unset WIRED_VALUE

WIRED_EXIT=1 darwin --report 4242
assert_eq "wired failure human" "unavailable" "$(kv "$cap_out" wired_limit)"
assert_eq "wired failure bytes" "" "$(kv "$cap_out" wired_limit_bytes)"
unset WIRED_EXIT

VMSTAT_FILE=$tmp/vm-comma darwin --report 4242
assert_eq "comma swapouts count" "2291844" "$(kv "$cap_out" swapouts_since_boot)"
assert_eq "comma swapouts bytes" "$SWAPOUTS_COMMA" "$(kv "$cap_out" swapouts_since_boot_bytes)"
assert_eq "large pageouts bytes" "$PAGEOUTS_COMMA" "$(kv "$cap_out" pageouts_since_boot_bytes)"
assert_eq "swap gauge is not the since-boot counter" "262144" "$(kv "$cap_out" swap_used_bytes)"
assert_eq "comma fixture footprint still rss" "$RSS_4242" "$(kv "$cap_out" footprint_bytes)"
unset VMSTAT_FILE

SWAP_EXIT=1 darwin --report 4242
assert_eq "swap failure human" "unavailable" "$(kv "$cap_out" swap_used)"
assert_eq "swap failure bytes empty" "" "$(kv "$cap_out" swap_used_bytes)"
unset SWAP_EXIT

SWAP_VALUE='total = 1024.00M  used = 0.00M  free = 1024.00M  (encrypted)' darwin --report 4242
assert_eq "real zero swap bytes" "0" "$(kv "$cap_out" swap_used_bytes)"
assert_eq "real zero swap human" "0 B" "$(kv "$cap_out" swap_used)"
unset SWAP_VALUE
SWAP_VALUE='total = 2048.00M  used = 1234.56M  free = 813.44M' darwin --report 4242
assert_eq "decimal megabyte swap" "1294529987" "$(kv "$cap_out" swap_used_bytes)"
unset SWAP_VALUE
SWAP_VALUE='total = 8.00G  used = 1.50G  free = 6.50G' darwin --report 4242
assert_eq "decimal gigabyte swap" "1610612736" "$(kv "$cap_out" swap_used_bytes)"
unset SWAP_VALUE
SWAP_VALUE='total = 1024,00M  used = 12,50M  free = 1011,50M' darwin --report 4242
assert_eq "comma decimal swap" "13107200" "$(kv "$cap_out" swap_used_bytes)"
unset SWAP_VALUE
SWAP_VALUE='total = 8192.00M  used = 1,234.56M  free = 6957.44M' darwin --report 4242
assert_eq "thousands comma swap" "1294529987" "$(kv "$cap_out" swap_used_bytes)"
unset SWAP_VALUE
SWAP_VALUE='total = 8192,00M  used = 1.234,56M  free = 6957,44M' darwin --report 4242
assert_eq "european dot-before-comma swap" "1294529987" "$(kv "$cap_out" swap_used_bytes)"
unset SWAP_VALUE
SWAP_VALUE='total = 8192.00M  used = 1.234,50M  free = 6957.50M' darwin --report 4242
assert_eq "european half-megabyte swap" "1294467072" "$(kv "$cap_out" swap_used_bytes)"
unset SWAP_VALUE

# Darwin --pid must not read a Linux DRM tree.
proc=$tmp/proc-darwin
mkdir -p "$proc/20/fdinfo"
cat >"$proc/20/fdinfo/0" << 'EOF'
drm-client-id: 4
drm-resident-system: 30720 MiB
EOF
reset_log
run PATH="$DPATH" UNAME_LOG="$uname_log" PROC_ROOT="$proc" \
  PS_FILE="$tmp/ps-match" IOREG_FILE="$tmp/ioreg-idle" \
  VMSTAT_FILE="$tmp/vm-live" WIRED_VALUE=92160 SWAP_VALUE="$SWAP_LIVE" \
  "$BASH_BIN" "$MEM" --pid 20
assert_eq "darwin ignores drm fdinfo" "1" "$cap_ec"
assert_eq "darwin drm tree is not a byte count" "error" "$cap_out"
assert_not_in "darwin did not return the drm total" "32212254720" "$cap_out"

# --- Linux DRM, with uname stubbed to Linux -------------------------------

linux() {
  reset_log
  run PATH="$LPATH" UNAME_LOG="$uname_log" PROC_ROOT="$proc" \
    "$BASH_BIN" "$MEM" "$@"
}

proc=$tmp/proc
rm -rf "$proc"
mkdir -p "$proc/20/fdinfo" "$proc/20/status" \
  "$proc/21/fdinfo" "$proc/22/fdinfo" "$proc/23/fdinfo" \
  "$proc/24/fdinfo" "$proc/25/fdinfo" "$proc/26/fdinfo" \
  "$proc/10/fdinfo" "$proc/11/fdinfo" "$proc/30/fdinfo"

# Mixed units. Client 1 is duplicated and must count once. Client 11 is not client 1.
cat >"$proc/20/fdinfo/0" << 'EOF'
drm-client-id: 1
drm-resident-system: 4096 B
drm-resident-vram: 2 KiB
drm-resident-gtt: 3 MiB
drm-resident-cpu: 1 GiB
EOF
cat >"$proc/20/fdinfo/1" << 'EOF'
drm-client-id: 1
drm-resident-system: 999 MiB
EOF
cat >"$proc/20/fdinfo/2" << 'EOF'
drm-client-id: 2
drm-resident-system: 512
drm-resident-vram: 4 KiB
drm-resident-gtt: 5 MiB
drm-resident-cpu: 2 GiB
drm-resident-stolen: 100 B
EOF
cat >"$proc/20/fdinfo/3" << 'EOF'
drm-client-id: 11
drm-resident-system: 8 B
EOF
MIX1=$((4096 + 2 * 1024 + 3 * 1048576 + 1073741824))
MIX2=$((512 + 4 * 1024 + 5 * 1048576 + 2 * 1073741824 + 100))
MIX=$((MIX1 + MIX2 + 8))
linux --pid 20 unified
assert_eq "linux uname stub ran" "Linux" "$(cat "$uname_log")"
assert_not_in "linux stub did not claim Darwin" "Darwin" "$(cat "$uname_log")"
assert_eq "mixed drm units" "$MIX" "$cap_out"
assert_eq "mixed drm exit" "0" "$cap_ec"
assert_not_in "duplicate client is not counted twice" "$((MIX + 999 * 1048576))" "$cap_out"

# 1.5 MiB + a bare byte count.
cat >"$proc/21/fdinfo/0" << 'EOF'
drm-client-id: 5
drm-resident-system: 1.5 MiB
drm-resident-vram: 100
EOF
linux --pid 21 unified
assert_eq "fractional resident plus bare bytes" "1572964" "$cap_out"

# Older drm-memory-* is KiB, and only when no drm-resident-* line exists.
cat >"$proc/22/fdinfo/0" << 'EOF'
drm-client-id: 3
drm-memory-vram: 2097152 KiB
drm-memory-gtt: 1024 KiB
EOF
MEM_ONLY=$((2097152 * 1024 + 1024 * 1024))
linux --pid 22 unified
assert_eq "drm-memory fallback bytes" "$MEM_ONLY" "$cap_out"
assert_eq "drm-memory fallback exit" "0" "$cap_ec"
linux --pid 22
assert_eq "drm-memory fallback in auto" "$MEM_ONLY" "$cap_out"

# resident wins; memory on the same file is not added.
cat >"$proc/23/fdinfo/0" << 'EOF'
drm-client-id: 6
drm-resident-system: 1 KiB
drm-memory-vram: 2097152 KiB
EOF
linux --pid 23
assert_eq "resident wins over drm-memory" "1024" "$cap_out"

# Client id alone must not hide a later file that has the sizes.
cat >"$proc/24/fdinfo/0" << 'EOF'
drm-client-id: 4
EOF
cat >"$proc/24/fdinfo/1" << 'EOF'
drm-client-id: 4
drm-resident-system: 30720 MiB
EOF
linux --pid 24
assert_eq "client id without sizes does not block the sibling" "32212254720" "$cap_out"
assert_eq "30 GiB exit" "0" "$cap_ec"

# Distinct ids 1 and 11 both count.
cat >"$proc/25/fdinfo/0" << 'EOF'
drm-client-id: 1
drm-resident-system: 1 KiB
EOF
cat >"$proc/25/fdinfo/1" << 'EOF'
drm-client-id: 11
drm-resident-system: 2 KiB
EOF
linux --pid 25
assert_eq "client ids 1 and 11 both count" "3072" "$cap_out"

cat >"$proc/26/fdinfo/0" << 'EOF'
drm-client-id: 8
drm-resident-system: 1 B
drm-resident-vram: 7 XB
EOF
linux --pid 26
assert_eq "unknown drm unit contributes 0" "1" "$cap_out"
assert_eq "unknown drm unit still exits 0" "0" "$cap_ec"
assert_in "unknown drm unit warns" "unknown unit" "$cap_err"

printf 'RssAnon:\t2048 kB\n' >"$proc/30/status"
cat >"$proc/30/fdinfo/0" << 'EOF'
drm-client-id: 9
drm-resident-system: 1 KiB
EOF
linux --pid 30
assert_eq "rss anon plus drm" "$((1024 + 2048 * 1024))" "$cap_out"

# nvidia-smi hit hides DRM. A miss, an empty table, or a dead command falls through.
# unified stays on DRM even when nvidia-smi is on PATH.
printf '%s\n' '10, 512' '10, 256' >"$tmp/nv-hit"
printf '%s\n' '11, 1.5' >"$tmp/nv-frac"
printf '%s\n' '99, 512' >"$tmp/nv-miss"
printf '%s\n' '10, 0' >"$tmp/nv-zero"
printf '%s\n' '10, 512' >"$tmp/nv-partial"
cat >"$proc/10/fdinfo/0" << 'EOF'
drm-client-id: 70
drm-resident-system: 30720 MiB
EOF
cat >"$proc/11/fdinfo/0" << 'EOF'
drm-client-id: 71
drm-resident-system: 1 KiB
EOF

nv() {
  reset_log
  file=$1
  shift
  run PATH="$NVPATH" UNAME_LOG="$uname_log" PROC_ROOT="$proc" \
    NVIDIA_FILE="$file" \
    ${NVIDIA_EXIT+NVIDIA_EXIT="$NVIDIA_EXIT"} \
    "$BASH_BIN" "$MEM" "$@"
}

nv "$tmp/nv-hit" --pid 10
assert_eq "nvidia rows sum and skip drm" "805306368" "$cap_out"
assert_eq "nvidia hit exit" "0" "$cap_ec"
nv "$tmp/nv-hit" --pid 10 unified
assert_eq "unified ignores nvidia and reads drm" "32212254720" "$cap_out"
nv "$tmp/nv-frac" --pid 11
assert_eq "fractional nvidia MiB" "1572864" "$cap_out"
assert_not_in "fraction was not rounded to 2 MiB first" "2097152" "$cap_out"
nv "$tmp/nv-miss" --pid 10
assert_eq "nvidia miss falls through to drm" "32212254720" "$cap_out"
nv "$tmp/nv-zero" --pid 10
assert_eq "nvidia zero row is a real zero" "0" "$cap_out"
nv "$tmp/empty" --pid 10
assert_eq "nvidia empty table falls through to drm" "32212254720" "$cap_out"
NVIDIA_EXIT=9 nv "$tmp/nv-hit" --pid 10
assert_eq "nvidia failure falls through to drm" "32212254720" "$cap_out"
unset NVIDIA_EXIT

reset_log
run PATH="$NVPATH" UNAME_LOG="$uname_log" PROC_ROOT="$proc" \
  NVIDIA_FILE="$tmp/nv-partial" \
  "$BASH_BIN" "$MEM" --pid 10,11
assert_eq "nvidia hit plus a drm miss" "$((512 * 1048576 + 1024))" "$cap_out"

# docker missing, and docker top with no process, both fail closed.
reset_log
run PATH="$LPATH" UNAME_LOG="$uname_log" PROC_ROOT="$proc" \
  "$BASH_BIN" "$MEM" srv
assert_eq "docker missing exit" "1" "$cap_ec"
assert_eq "docker missing stdout" "error" "$cap_out"
assert_in "docker missing stderr" "docker not found; cannot inspect container 'srv'" "$cap_err"
assert_eq "docker missing still used the Linux stub" "Linux" "$(cat "$uname_log")"

reset_log
run PATH="$DOCKPATH" UNAME_LOG="$uname_log" PROC_ROOT="$proc" \
  DOCKER_EMPTY=1 \
  "$BASH_BIN" "$MEM" srv
assert_eq "container missing exit" "1" "$cap_ec"
assert_eq "container missing stdout" "error" "$cap_out"
assert_in "container missing stderr" "container 'srv' not found or not running" "$cap_err"

reset_log
run PATH="$DOCKPATH" UNAME_LOG="$uname_log" PROC_ROOT="$proc" \
  DOCKER_PIDS=22 \
  "$BASH_BIN" "$MEM" srv
assert_eq "docker top uses the container pids" "0" "$cap_ec"
assert_eq "docker top drm-memory total" "$MEM_ONLY" "$cap_out"

linux omlx telemetry
assert_eq "linux telemetry exit" "0" "$cap_ec"
assert_eq "linux telemetry rss empty" "" "$(kv "$cap_out" rss_bytes)"
assert_eq "linux telemetry metal empty" "" "$(kv "$cap_out" metal_in_use_bytes)"
assert_eq "linux telemetry swap empty" "" "$(kv "$cap_out" swap_used_bytes)"
assert_eq "linux telemetry process status" "missing" "$(kv "$cap_out" process_status)"
assert_not_in "linux telemetry is not an error integer" "error" "$cap_out"

printf '\npassed %s failed %s\n' "$pass" "$fail"
if [ "$fail" -ne 0 ]; then
  exit 1
fi
