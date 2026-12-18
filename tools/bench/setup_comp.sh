#!/bin/bash
# Build the speed competitors at the commits the 2026-12-17 rows used: mometal d757431 (tinjakr/mometal, MIT) and
# filliptm qwen4-metal4 76923b3 (filliptm/qwen4-35b-a3b-metal-inference, metal4_engine/, MIT), into $W/mometal and
# $W/filliptm (the defaults of MOMETAL and FILLIPTM in env.inc). Release builds of the CLI targets only. Builds load
# the machine, so run this when nothing is benchmarking.
# usage: W=<work dir> tools/bench/setup_comp.sh
set -euo pipefail
W=${W:?}
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH
if command -v cmake >/dev/null; then CM=(cmake); else CM=(uvx cmake); fi
cd "$W"
if [[ ! -x mometal/build/mometal ]]; then
  [[ -d mometal ]] || git clone -q https://github.com/tinjakr/mometal mometal
  git -C mometal checkout -q d757431
  "${CM[@]}" -S mometal -B mometal/build -DCMAKE_BUILD_TYPE=Release > build_mometal.log 2>&1
  "${CM[@]}" --build mometal/build -j"$(sysctl -n hw.ncpu)" --target mometal >> build_mometal.log 2>&1
fi
echo "mometal $(git -C mometal rev-parse HEAD) $(mometal/build/mometal --version 2>&1 | head -1)" | tee -a versions_comp.txt
if [[ ! -x filliptm/metal4_engine/build/qwen4-metal4 ]]; then
  [[ -d filliptm ]] || git clone -q https://github.com/filliptm/qwen4-35b-a3b-metal-inference filliptm
  git -C filliptm checkout -q 76923b35c18db7a5b5147f595c08196ef3d3e2f3
  "${CM[@]}" -S filliptm/metal4_engine -B filliptm/metal4_engine/build -DCMAKE_BUILD_TYPE=Release > build_filliptm.log 2>&1
  "${CM[@]}" --build filliptm/metal4_engine/build -j"$(sysctl -n hw.ncpu)" --target qwen4-metal4 >> build_filliptm.log 2>&1 \
    || "${CM[@]}" --build filliptm/metal4_engine/build -j"$(sysctl -n hw.ncpu)" >> build_filliptm.log 2>&1
fi
echo "filliptm $(git -C filliptm rev-parse HEAD) $(filliptm/metal4_engine/build/qwen4-metal4 --version 2>&1 | head -1)" | tee -a versions_comp.txt
echo COMP_OK
