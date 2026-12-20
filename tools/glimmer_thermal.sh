#!/bin/bash
# Decode speed cool against hot on one Mac: wait until the GPU sensor reads below COOL_C, time a decode pass at
# depth 2,048 (eryth --decode-at) and read bandwidth (BW_EXE, a read-only kernel), then heat the GPU with a 32K
# prefill and time both again. Each step prints the hottest GPU sensor (tools/machine_state.py SMC) before and after.
# usage: tools/glimmer_thermal.sh MODEL_DIR IDS_32K [BW_EXE]   env: COOL_C [55], PY [python3], ERYTH [build/eryth]
set -euo pipefail
M=${1:?model dir}; IDS=${2:?32K ids file}; BW=${3:-}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python3}; E=${ERYTH:-$ROOT/build/eryth}; COOL=${COOL_C:-55}
# the hottest GPU sensor in whole degrees C; "unknown" when the SMC read fails (another sampler can hold it)
temp() {
  "$PY" -c "
import sys, time
sys.path.insert(0, '$ROOT/tools')
import machine_state as m
for _ in range(10):
    t = m.SMC().sample().get('gpu_temp_c')
    if t is not None:
        print(int(t)); break
    time.sleep(0.5)
else:
    print('unknown')"
}
step() {
  local t0; t0=$(temp)
  echo "== $1 (GPU $t0 C)"
  shift; "$@" 2>&1 | grep -E "GPU ms per pass|GB/s|glimmer prefill" || true
  echo "   after: GPU $(temp) C"
}
# wait at most WAIT_S [180] s for the GPU to cool below COOL_C (the caller may hold the GPU lock)
# (fails closed: no reading, or never cool enough, stops the script)
cool=0
for i in $(seq $(( ${WAIT_S:-180} / 5 ))); do t=$(temp); [ "$t" != unknown ] && [ "$t" -lt "$COOL" ] && { cool=1; break; }; sleep 5; done
[ $cool = 1 ] || { echo "glimmer_thermal: the GPU did not read below $COOL C (last: $t)" >&2; exit 1; }
step "cool: decode at depth 2048" "$E" --model "$M" --ids "$IDS" --decode-at 2048 --gen 128
[ -n "$BW" ] && step "cool: read bandwidth" "$BW"
step "heat: 32K prefill" "$E" --model "$M" --ids "$IDS" --gen 1 --warmup 0
step "hot: decode at depth 2048" "$E" --model "$M" --ids "$IDS" --decode-at 2048 --gen 128
[ -n "$BW" ] && step "hot: read bandwidth" "$BW"
exit 0
