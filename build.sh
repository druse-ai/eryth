#!/bin/bash
# Build eryth (Metal engine) with clang++ only; kernels are embedded as source and compiled at startup
# with per-model/per-machine macros. Output: build/eryth
# MACOSX_DEPLOYMENT_TARGET: default and minimum 15.0 (the kernels need Metal language 3.2, macOS 15).
set -euo pipefail
cd "$(dirname "$0")"
MIN=15.0
export MACOSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET:-$MIN}
if ! awk -v t="$MACOSX_DEPLOYMENT_TARGET" -v m="$MIN" 'BEGIN { split(t, a, "."); split(m, b, ".");
    exit !(a[1] * 1000 + a[2] >= b[1] * 1000 + b[2]) }'; then
  echo "MACOSX_DEPLOYMENT_TARGET=$MACOSX_DEPLOYMENT_TARGET is below $MIN; eryth needs macOS $MIN (Metal 3.2)" >&2
  exit 1
fi
mkdir -p build
xxd -i -n kernels_metal src/kernels.metal > build/kernels_src.h
clang++ -std=c++17 -O2 -fobjc-arc -Wall -Wno-unused-function -Ibuild src/engine.mm \
  -mmacosx-version-min="$MACOSX_DEPLOYMENT_TARGET" -framework Metal -framework Foundation -o build/eryth
# Offline compile of the kernels for every weight width and KV cache variant the engine selects (MODEL_BITS 4/8;
# KV8=0, KV8=1 with BK8=1 (the --kv 8 default) and KV8=1 with BK8=0 (QW_BK8=0)), when the Metal toolchain is
# present. A missing toolchain only skips this (the engine compiles the kernels at startup); a compile error fails.
probe=build/toolchain_probe.metal
echo 'kernel void probe_k() {}' > "$probe"
if xcrun metal -std=metal3.2 -c "$probe" -o build/toolchain_probe.air >/dev/null 2>&1; then
  for b in 4 8; do
    for kv in "0 0" "1 1" "1 0"; do
      set -- $kv
      xcrun metal -std=metal3.2 -DMODEL_BITS=$b -DKV8=$1 -DBK8=$2 -DNSG=2 -c src/kernels.metal \
        -o build/k$b-kv$1-bk$2.air
    done
  done
  echo "offline kernel check passed (MODEL_BITS 4/8 x KV8/BK8 0/0, 1/1, 1/0)"
else
  echo "skipped the offline kernel check (no Metal toolchain: xcodebuild -downloadComponent MetalToolchain);" \
       "kernels compile at startup"
fi
rm -f "$probe" build/toolchain_probe.air
echo "built build/eryth (macOS $MACOSX_DEPLOYMENT_TARGET+)"
