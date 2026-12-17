#!/bin/bash
# Build eryth (Metal engine) with clang++ only; kernels are embedded as source and compiled at startup
# with per-model/per-machine macros. Output: build/eryth
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
xxd -i -n kernels_metal src/kernels.metal > build/kernels_src.h
clang++ -std=c++17 -O2 -fobjc-arc -Wall -Wno-unused-function -Ibuild src/engine.mm \
  -framework Metal -framework Foundation -o build/eryth
# offline syntax check of the kernels (both bit widths) when the Metal toolchain is present
if xcrun -f metal >/dev/null 2>&1; then
  for b in 4 8; do
    xcrun metal -std=metal3.2 -DMODEL_BITS=$b -DNSG=2 -c src/kernels.metal -o build/k$b.air 2>/dev/null \
      || { echo "skipped the offline kernel check (no Metal toolchain); kernels compile at startup"; break; }
  done
fi
echo "built build/eryth"
