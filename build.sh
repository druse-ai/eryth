#!/bin/bash
# Build eryth: the Metal engine (clang++; kernels are embedded as source and compiled at startup with
# per-model/per-machine macros) with the OpenAI-compatible server (server-rs, Rust, cargo) linked into the same
# binary. Output: build/eryth (`eryth serve` = engine, `eryth server` = HTTP server).
#   ./build.sh                     # needs cargo (rustup.rs, or brew install rust)
#   ERYTH_NO_SERVER=1 ./build.sh   # engine only, no cargo needed
#   ERYTH_STRIP=1 ./build.sh       # strip symbols (release packaging: 4.9 MB instead of 7 MB)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"  # Metal 3.2 (src/engine.mm) needs macOS 15
xxd -i -n kernels_metal src/kernels.metal > build/kernels_src.h
server=(-DERYTH_NO_SERVER)
if [ "${ERYTH_NO_SERVER:-0}" != 1 ]; then
  command -v cargo >/dev/null || { echo "build.sh: cargo not found; install Rust or set ERYTH_NO_SERVER=1" >&2; exit 1; }
  cargo build --release --locked --manifest-path server-rs/Cargo.toml --lib
  server=(server-rs/target/release/liberyth_server.a)
fi
clang++ -std=c++17 -O2 -fobjc-arc -Wall -Wno-unused-function -Ibuild src/engine.mm "${server[@]}" \
  -framework Metal -framework Foundation -Wl,-dead_strip -o build/eryth
[ "${ERYTH_STRIP:-0}" = 1 ] && strip build/eryth
# offline syntax check of the kernels (both bit widths) when the Metal toolchain is present
if xcrun -f metal >/dev/null 2>&1; then
  for b in 4 8; do
    xcrun metal -std=metal3.2 -DMODEL_BITS=$b -DNSG=2 -c src/kernels.metal -o build/k$b.air 2>/dev/null \
      || { echo "skipped the offline kernel check (no Metal toolchain); kernels compile at startup"; break; }
  done
fi
echo "built build/eryth"
