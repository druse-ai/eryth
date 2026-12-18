#!/bin/bash
# eryth 0.2.2 phase of the canonical set (2026-12-17, 19:10): the README shows 0.2.2, so eryth was measured again at
# druse-ai/eryth 0e552c9 on the canon 0.2.1 prompts, lengths and gens. These are the eryth rows in the published
# tables (docs/bench/canon-2026-12-17.jsonl). The competitor rows of canon 0.2.1 stay valid; the 0.2.1 eryth rows stay
# as history.
#
# Configs (both with the release's defaults: no --nsg, no tune profile, KV 16, warm-up 1024):
#   exact-plain : --exact-plain (no drafting)
#   default     : no mode flag. 0.2.2 drafts by default with the drafters it finds; here they are found in
#                 ERYTH_CACHE=$E/drafter-cache, which links the host's existing drafter files in the layout
#                 `eryth drafters` writes (mtp/qwen4-35b-a3b-mtp-<bits>bit.safetensors, dflash2/), as on a Mac
#                 where `eryth drafters --with-dflash` was run. `eryth drafters --list` output is logged.
#                 --ref-tokens = the same cell's exact-plain stream, so every default row records its stream
#                 identity (tokens_matched_vs_ref).
#   The fastest exact configuration measured before (--fast-exact) is what 0.2.2 ships as the default: no third config.
# Cells (canon 0.2.1 eryth cells, KV 16): 4-bit 2K-256K gen 128 (--ctx = length) and 2K-64K gen 256
# (--ctx = length + 512); m5max also 8-bit 2K-1M gen 128. The KV8 rows (lossy) are not repeated.
#
# usage: HOSTKIND=m4max|m4pro|m5max W=<work dir> E=<dir for a fresh 0.2.2 clone> MODEL4=<snapshot> [MODEL8=<snapshot>]
#          tools/bench/e022_driver.sh [build pre rows]     (settings: env.inc; MODEL8 only on m5max)
#   WAIT_PID: wait for this pid to exit first (the machine's previous queue)
#   steps: build pre rows (default) | cells (CELLS="BITS:LEN:GEN ...", with OUT_NAME=<own dir> for a redo)
set -uo pipefail
source "$(dirname "$0")/env.inc"
E=${E:?set E to the directory for the 0.2.2 clone and build}
COMMIT=${COMMIT:-0e552c9}
OUT=$W/out/${OUT_NAME:-E022}; mkdir -p "$OUT/streams" "$OUT/preflight"   # OUT_NAME: a redo's own dir
export RESULTS=$OUT/results.jsonl
export TAG=canon-0.2.2-$HOSTKIND-2026-12-17
export IGNORE='lockf|e022_driver|MTLCompilerService|ANECompilerService|node_exporter'
LOADMAX=${LOADMAX:-2.5}; TRIES=${TRIES:-3}; GATE_MAX=${GATE_MAX:-900}; IGNORE_GATE='MTLCompilerService|ANECompilerService|node_exporter'
M4=$M
case $HOSTKIND in
  m4max|m4pro) MTPS="$MTPW"; PRE_CTX=262144; L4="2048 16384 65536 131072 262144"; L8= ;;
  m5max) M8=${M8:?set MODEL8 to the mlx-community 8-bit snapshot directory}
         MTPS="$MTPW $MTPW8"; PRE_CTX=1048576
         L4="2048 16384 65536 131072 262144"; L8="2048 16384 65536 131072 262144 524288 1048576" ;;
esac
export ERYTH_CACHE=$E/drafter-cache
LOGF=$OUT/driver.log
log() { echo "$(date '+%F %T') $*" | tee -a "$LOGF"; }
cd "$R"   # rows run through this checkout's tools/bench.sh (prompt check, state sampling) and tools/rowguard.py
source "$H/rowlib.inc"

if [[ -n ${WAIT_PID:-} ]]; then
  log "waiting for pid $WAIT_PID"; while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
fi
log "start $HOSTKIND load $(sysctl -n vm.loadavg) $(sysctl vm.swapusage)"

build() {  # fresh checkout and build under the GPU lock (exclusive: nothing else benchmarks meanwhile)
  "${LOCKS[@]}" bash -c '
    set -e
    [[ -d "$1/.git" ]] || git clone -q https://github.com/druse-ai/eryth.git "$1"
    cd "$1"; git fetch -q origin; git checkout -q "$2"
    ./build.sh > build.log 2>&1' _ "$E" "$COMMIT" || { log "build FAILED (see $E/build.log)"; exit 1; }
  log "eryth $(git -C "$E" rev-parse --short HEAD) $("$E/build/eryth" --version 2>&1 | head -1) binary sha1 $(shasum "$E/build/eryth" | cut -c1-12)"
  mkdir -p "$ERYTH_CACHE/mtp"
  for f in $MTPS; do ln -sf "$f" "$ERYTH_CACHE/mtp/$(basename "$f")"; done
  ln -sfn "$DF" "$ERYTH_CACHE/dflash2"
  for m in "$M4" ${M8:-}; do
    log "drafters --list for $(basename "$(dirname "$(dirname "$m")")"): $("$E/build/eryth" drafters --model "$m" --list 2>&1 | tr '\n' ' ')"
  done
}

srv_wait() {  # srv_wait PID URL: until a 1-token chat reply comes back
  until curl -sf "$2/v1/chat/completions" -H 'Content-Type: application/json' \
      -d '{"model":"x","messages":[{"role":"user","content":"hi"}],"max_tokens":1}' > /dev/null 2>&1; do
    kill -0 "$1" 2>/dev/null || return 1
    sleep 2
  done
}
pre() {  # the release's own server on this build, its defaults (drafters found in ERYTH_CACHE), under the lock
  local d=$OUT/preflight
  "${LOCKS[@]}" bash -c '
    "$1/build/eryth" server --model "$2" --ctx "$3" --kv 16 --port 8133 > "$4/eryth-server.log" 2>&1 & p=$!
    for i in $(seq 600); do curl -sf http://127.0.0.1:8133/v1/chat/completions -H "Content-Type: application/json" \
      -d "{\"model\":\"x\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" > /dev/null 2>&1 && break
      kill -0 $p 2>/dev/null || { echo "server died"; exit 3; }; sleep 2; done
    python3 "$5" --port 8133 --thinking --ctx "$3" --out "$4/preflight_eryth022.json"; rc=$?
    curl -s http://127.0.0.1:8133/health > "$4/eryth022_health.json"
    kill $p; wait $p 2>/dev/null; pkill -f "eryth serve" 2>/dev/null; exit $rc' _ "$E" "$M4" "$PRE_CTX" "$d" "$H/llm_preflight.py"
  log "preflight eryth 0.2.2 rc $?: $(cat "$d/preflight_eryth022.json" 2>/dev/null | head -c 600)"
}

cell() {  # cell BITS MODEL LEN GEN CTX: exact-plain, then the default with the plain stream as reference
  local b=$1 m=$2 d=$3 g=$4 c=$5 sfx="" pre=""; (( g != 128 )) && sfx="-g$g"; (( b != 4 )) && pre="w$b-"
  local pl=$OUT/streams/eryth022-${pre}plain${sfx}_$d.txt df=$OUT/streams/eryth022-${pre}default${sfx}_$d.txt
  EVIDENCE="$pl" row "eryth022-${pre}plain$sfx-$d" "$E/build/eryth" --model "$m" --ids "$P/ids_$d.txt" --gen "$g" \
    --ctx "$c" --kv 16 --warmup 1024 --out "$pl" --quiet --results - --tag "$TAG" --exact-plain
  local ref=(); [[ -s $pl ]] && ref=(--ref-tokens "$pl")
  EVIDENCE="$df" row "eryth022-${pre}default$sfx-$d" "$E/build/eryth" --model "$m" --ids "$P/ids_$d.txt" --gen "$g" \
    --ctx "$c" --kv 16 --warmup 1024 --out "$df" --quiet --results - --tag "$TAG" ${ref[@]+"${ref[@]}"}
}
cells() {  # CELLS="BITS:LEN:GEN ..." : single cells again (plain + default pair), e.g. a redo in OUT_NAME=E022-R2
  local x b d g m c
  for x in ${CELLS:-}; do
    IFS=: read -r b d g <<< "$x"; m=$M4; (( b == 8 )) && m=$M8; c=$d; (( g != 128 )) && c=$((d + 512))
    cell "$b" "$m" "$d" "$g" "$c"
  done
}
rows() {
  for d in $L4; do cell 4 "$M4" "$d" 128 "$d"; done
  for d in 2048 16384 65536; do cell 4 "$M4" "$d" 256 $((d + 512)); done
  for d in $L8; do cell 8 "$M8" "$d" 128 "$d"; done
}

for step in ${*:-build pre rows}; do
  log "step $step"
  $step
done
log "e022 done; $(sysctl vm.swapusage)"
