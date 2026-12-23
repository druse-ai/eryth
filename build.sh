#!/bin/bash
# Build eryth: the Metal engine (clang++; kernels are embedded as source and compiled at startup with
# per-model/per-machine macros) with the OpenAI-compatible server (server-rs, Rust, cargo) linked into the same
# binary. Output: build/eryth (`eryth serve` = engine, `eryth server` = HTTP server).
#   ./build.sh                     # needs cargo (rustup.rs, or brew install rust)
#   ERYTH_NO_SERVER=1 ./build.sh   # engine only, no cargo needed
#   ERYTH_STRIP=1 ./build.sh       # strip symbols (release packaging: 9.1 MB instead of 12.3 MB)
# MACOSX_DEPLOYMENT_TARGET: default and minimum 15.0 (the kernels need Metal language 3.2, macOS 15); it applies to
# the Rust part too (cargo and cc read it).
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
# one kernel source: kernels.metal, then the prefill kernels for GPUs without tensor ops (kernels_sg.metal) and the
# rotary-position ones (kernels_rope.metal); the vision tower's is its own
cat src/kernels.metal src/kernels_sg.metal src/kernels_rope.metal > build/kernels.metal
xxd -i -n kernels_metal build/kernels.metal > build/kernels_src.h
xxd -i -n kernels_vision_metal src/kernels_vision.metal > build/kernels_vision_src.h
# Muse Glimmer's kernels: their own source (src/glimmer*.mm)
cat src/kernels_glimmer.metal src/kernels_glimmer_draft.metal > build/kernels_glimmer.metal  # + its DFlash drafter
cat src/kernels_vision.metal src/kernels_glimmer_vision.metal > build/kernels_glimmer_vision.metal  # its vision tower
xxd -i -n kernels_glimmer_vision_metal build/kernels_glimmer_vision.metal > build/kernels_glimmer_vision_src.h
xxd -i -n kernels_glimmer_metal build/kernels_glimmer.metal > build/kernels_glimmer_src.h
# Breeze TTS 2 kernels: transformer + audio codec (src/breeze*.mm)
xxd -i -n kernels_breeze_metal src/kernels_breeze.metal > build/kernels_breeze_src.h
xxd -i -n kernels_breeze_codec_metal src/kernels_breeze_codec.metal > build/kernels_breeze_codec_src.h
server=(-DERYTH_NO_SERVER)
if [ "${ERYTH_NO_SERVER:-0}" = 1 ]; then
  echo "build.sh: WARNING: ERYTH_NO_SERVER=1: building the engine only, without 'eryth server' (not for release)" >&2
else
  command -v cargo >/dev/null || { echo "build.sh: cargo not found; install Rust or set ERYTH_NO_SERVER=1" >&2; exit 1; }
  cargo build --release --locked --manifest-path server-rs/Cargo.toml --lib
  server=(server-rs/target/release/liberyth_server.a)
fi
clang++ -std=c++17 -O2 -fobjc-arc -Wall -Wno-unused-function -Ibuild src/*.mm "${server[@]}" \
  -mmacosx-version-min="$MACOSX_DEPLOYMENT_TARGET" -framework Metal -framework Foundation -framework IOKit -Wl,-dead_strip \
  -o build/eryth
if [ "${ERYTH_STRIP:-0}" = 1 ]; then strip build/eryth; fi
# Offline compile of the kernels for every weight width and KV cache variant the engine selects (MODEL_BITS 4/8;
# KV8=0, KV8=1 with BK8=1 (the --kv 8 default) and KV8=1 with BK8=0 (QW_BK8=0)), when the Metal toolchain is
# present. A missing toolchain only skips this (the engine compiles the kernels at startup); a compile error fails.
probe=build/toolchain_probe.metal
echo 'kernel void probe_k() {}' > "$probe"
if xcrun metal -std=metal3.2 -c "$probe" -o build/toolchain_probe.air >/dev/null 2>&1; then
  read -r -a shape <<< "$(build/eryth shape-macros)"  # Qwen4-35B-A3B's shapes (the kernels need them as macros)
  for b in 4 8; do
    for kv in "0 0" "1 1" "1 0"; do
      set -- $kv
      xcrun metal -std=metal3.2 "${shape[@]}" -DMODEL_BITS=$b -DKV8=$1 -DBK8=$2 -DNSG=2 -c build/kernels.metal \
        -o build/k$b-kv$1-bk$2.air
    done
  done
  # 4-bit weights with 8-bit router and shared-expert gates (mlx-lm's mixed conversions)
  xcrun metal -std=metal3.2 "${shape[@]}" -DMODEL_BITS=4 -DGATE_BITS=8 -DKV8=0 -DBK8=0 -DNSG=2 -c build/kernels.metal \
    -o build/k4-g8.air
  echo "offline kernel check passed (MODEL_BITS 4/8 x KV8/BK8 0/0, 1/1, 1/0; 4-bit with 8-bit gates)"
  # what the engine compiles when the first image arrives: the vision tower, and the kernels with positions on 3 axes
  xcrun metal -std=metal3.2 "${shape[@]}" -DVH=1152 -DVHEADS=16 -DVD=72 -DSSQS=512 -c src/kernels_vision.metal -o build/kv.air
  for kv in "0 0" "1 1" "1 0"; do
    set -- $kv
    xcrun metal -std=metal3.2 "${shape[@]}" -DMODEL_BITS=4 -DKV8=$1 -DBK8=$2 -DMROPE=1 -DNAXONLY=1 -c build/kernels.metal \
      -o build/kr-kv$1-bk$2.air
  done
  echo "offline vision kernel check passed"
  xcrun metal -std=metal3.2 -c build/kernels_glimmer.metal -o build/kglimmer.air  # default macros: Muse Glimmer 1.5 30B
  xcrun metal -std=metal3.2 -DVH=1536 -DVHEADS=16 -DVD=96 -DVEPS=1e-5f -DHID=6656 -DEPS=1e-5f -DNHC=1 -DSSQS=26 \
    -c build/kernels_glimmer_vision.metal -o build/kgv.air
  echo "offline Muse Glimmer kernel check passed"
  xcrun metal -std=metal3.2 -c src/kernels_breeze.metal -o build/kbreeze.air
  xcrun metal -std=metal3.2 -c src/kernels_breeze_codec.metal -o build/kbreeze_codec.air
  echo "offline Breeze TTS 2 kernel check passed"
  # the tensor-op matmul library (M5 and later: the engine builds it at Metal 4.0 when the GPU has neural
  # accelerators), when this SDK knows Metal 4
  if echo 'kernel void probe_k() {}' | xcrun metal -std=metal4.0 -x metal -c - -o /dev/null 2>/dev/null; then
    for b in 4 8; do
      xcrun metal -std=metal4.0 "${shape[@]}" -DMODEL_BITS=$b -DNAX=1 -DNAXONLY=1 -DNSG=2 -c build/kernels.metal \
        -o build/kn$b.air
    done
    xcrun metal -std=metal4.0 "${shape[@]}" -DMODEL_BITS=4 -DGATE_BITS=8 -DNAX=1 -DNAXONLY=1 -DNSG=2 -c build/kernels.metal \
      -o build/kn4-g8.air
    echo "offline tensor-op kernel check passed (Metal 4.0, MODEL_BITS 4/8)"
  else
    echo "skipped the offline tensor-op kernel check (this SDK has no Metal 4.0)"
  fi
else
  echo "skipped the offline kernel check (no Metal toolchain: xcodebuild -downloadComponent MetalToolchain);" \
       "kernels compile at startup"
fi
rm -f "$probe" build/toolchain_probe.air
echo "built build/eryth (macOS $MACOSX_DEPLOYMENT_TARGET+)"
