#!/usr/bin/env bash
# Compile a solver with the fixed ranked flags. Used by benchmark.sh and CI, so
# what CI checks is exactly what the benchmark builds.
#
#   tools/build-solver.sh <solver-dir> <cuda-arch> <output>
#
# Env: NVCC                path to nvcc (default: PATH). Paths are relative to the repo root.
#      TPOW_BUILD_SANDBOX  auto (default): compile inside bubblewrap when it works, else warn;
#                          required: fail without the sandbox (ranked CI); off: never sandbox.
#
# The solver sources are UNTRUSTED. A compiler runs no code, but the preprocessor
# (#include "/abs/path") and the assembler (asm(".incbin \"/abs/path\"")) read any
# file the build user can read into the binary (docs/SECURITY-REVIEW.md H2). The
# sandbox therefore exposes only the toolchain, CUTLASS, worker/ and the solver
# directory, read-only and without network, and nvcc writes into a private
# directory that is copied out afterwards.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd -P)"

[[ $# -eq 3 ]] || { echo "usage: tools/build-solver.sh <solver-dir> <cuda-arch> <output>" >&2; exit 2; }
SRC="$1" ARCH="$2" OUT="$3"
NVCC="${NVCC:-$(command -v nvcc || true)}"
[[ -n "$NVCC" ]] || { echo "build-solver.sh: nvcc not found" >&2; exit 1; }
[[ -d third_party/cutlass/include ]] || { echo "build-solver.sh: run tools/fetch-cutlass.sh first" >&2; exit 1; }
MODE="${TPOW_BUILD_SANDBOX:-auto}"

SRC_ABS="$(cd "$SRC" && pwd -P)"
NVCC_ABS="$(cd "$(dirname "$NVCC")" && pwd -P)/$(basename "$NVCC")"
CUDA_ROOT="$(dirname "$(dirname "$NVCC_ABS")")"
CUDA_ROOT_REAL="$(cd "$CUDA_ROOT" && pwd -P)"

mapfile -t SOURCES < <(find "$SRC_ABS" -maxdepth 1 -type f \( -name '*.cu' -o -name '*.cpp' \) | LC_ALL=C sort)
[[ ${#SOURCES[@]} -gt 0 ]] || { echo "build-solver.sh: no .cu/.cpp sources in $SRC" >&2; exit 1; }

WORK="$(mktemp -d)"
trap 'rm -rf -- "$WORK"' EXIT
NVCC_CMD=("$NVCC_ABS" -O3 -std=c++17 -arch="$ARCH" -lineinfo
  -I "$ROOT/worker" -I "$SRC_ABS" -I "$ROOT/third_party/cutlass/include" -I "$ROOT/third_party/cutlass/tools/util/include"
  --expt-relaxed-constexpr
  "$ROOT/worker/main.cpp" "${SOURCES[@]}"
  -L "$CUDA_ROOT/lib64" -lcublasLt -lcublas
  -o "$WORK/solver")

sandbox_cmd() {
  local a=(bwrap --unshare-all --die-with-parent --new-session --cap-drop ALL --clearenv
    --setenv PATH /usr/local/bin:/usr/bin:/bin --setenv HOME "$WORK" --setenv TMPDIR "$WORK" --setenv LANG C)
  local p
  for p in /usr /bin /sbin /lib /lib32 /lib64 /libx32; do
    if [[ -L "$p" ]]; then a+=(--symlink "$(readlink "$p")" "$p")
    elif [[ -d "$p" ]]; then a+=(--ro-bind "$p" "$p"); fi
  done
  for p in /etc/ld.so.cache /etc/ld.so.conf /etc/ld.so.conf.d /etc/alternatives; do
    [[ -e "$p" ]] && a+=(--ro-bind "$p" "$p")
  done
  a+=(--dev /dev --proc /proc --tmpfs /tmp)
  # Toolchain and inputs, read-only, at their paths (CUDA may live outside /usr).
  # Paths already inside a bound system directory need no extra bind.
  local seen=" "
  for p in "$CUDA_ROOT_REAL" "$CUDA_ROOT" "$ROOT/worker" "$ROOT/third_party/cutlass" "$SRC_ABS"; do
    case "$p" in /usr/*|/bin/*|/sbin/*|/lib/*|/lib32/*|/lib64/*|/libx32/*) continue ;; esac
    [[ "$seen" == *" $p "* ]] && continue
    seen+="$p "
    a+=(--ro-bind "$p" "$p")
  done
  a+=(--bind "$WORK" "$WORK" --chdir "$WORK")
  printf '%s\0' "${a[@]}"
}

USE_SANDBOX=0
if [[ "$MODE" != off ]]; then
  if command -v bwrap >/dev/null 2>&1 && bwrap --unshare-all --ro-bind / / true 2>/dev/null; then
    USE_SANDBOX=1
  elif [[ "$MODE" == required ]]; then
    echo "build-solver.sh: TPOW_BUILD_SANDBOX=required but bubblewrap is unavailable or not permitted" >&2; exit 1
  else
    echo "build-solver.sh: WARNING: compiling untrusted solver code WITHOUT a sandbox (install bubblewrap)" >&2
  fi
fi

echo "-- building solver from $SRC (${#SOURCES[@]} files, -arch=$ARCH, sandbox: $([[ $USE_SANDBOX == 1 ]] && echo bwrap || echo none))"
if [[ $USE_SANDBOX == 1 ]]; then
  mapfile -d '' SB < <(sandbox_cmd)
  "${SB[@]}" -- "${NVCC_CMD[@]}"
else
  (cd "$WORK" && "${NVCC_CMD[@]}")
fi
cp "$WORK/solver" "$OUT"
