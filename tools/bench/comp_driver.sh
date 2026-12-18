#!/bin/bash
# Competitor rows (2026-12-17): mometal exact / default / DFlash and filliptm plain / DFlash on the canonical ids
# through their OpenAI servers (race_client.py), speed at 2K/16K/64K (128 tokens), then 256-token greedy streams at 2K
# and 16K for every mode plus eryth plain and mlx-vlm (bf16 reference path) on the same weights, for the
# first-divergence checks afterwards (first_div.py, stream_lossless.py). Every row through tools/bench.sh (machine
# state) and tools/rowguard.py (rowlib.inc), gated and redone while contended, inside the GPU lock. 4-bit weights.
# The 2026-12-17 rows ran eryth v0.2.1 (its plain decode needs no --exact-plain).
#
# usage: HOSTKIND=m4max|m4pro|m5max W=<work dir> MODEL4=<snapshot> [OUT_NAME=COMP] tools/bench/comp_driver.sh \
#          [speed] [streams] [redo] [redo256] [block]          (settings: env.inc)
set -uo pipefail
source "$(dirname "$0")/env.inc"
cd "$R"
OUT=$W/out/${OUT_NAME:-COMP}; mkdir -p "$OUT/streams"
export RESULTS=$OUT/results.jsonl
export TAG=canon-0.2.1-$HOSTKIND-2026-12-17-comp
export IGNORE='mometal|qwen4-metal4|race_client|lockf|comp_driver|MTLCompilerService|node_exporter|ref\.py'
LOADMAX=${LOADMAX:-2.5}; TRIES=${TRIES:-3}; GATE_MAX=${GATE_MAX:-900}; IGNORE_GATE='MTLCompilerService|node_exporter'
MOMC=d757431; FILC=76923b3
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/driver.log"; }
source "$H/rowlib.inc"
rc() {  # rc NAME GEN LEN CTX ENGINE COMMIT WEIGHTS SETTINGS ENV SERVERCMD
  local name=$1 gen=$2 d=$3 ctx=$4 sfx=""; (( gen != 128 )) && sfx="-g$gen"
  [[ -n ${ONLY:-} && $name != "$ONLY" ]] && return 0
  EVIDENCE="$OUT/streams/$name${sfx}_$d.log $OUT/streams/$name${sfx}_$d.txt" \
    row "$name$sfx-$d" "$PY" "$H/race_client.py" --engine "$5" --commit "$6" --weights "$7" --settings "$8" \
    --env "$9" --server-cmd "${10//\{ctx\}/$ctx}" --ids "$P/ids_$d.txt" --gen "$gen" --tokenizer "$M/tokenizer.json" \
    --log "$OUT/streams/$name${sfx}_$d.log" --out "$OUT/streams/$name${sfx}_$d.txt" --tag "$TAG" --label "$name$sfx"
}
modes() {  # modes GEN LEN CTX
  local g=$1 d=$2 c=$3
  local MS="$MOM serve $M --port {port} --max-seq {ctx} --no-keep-warm"
  rc mometal-exact $g $d $c mometal $MOMC "mlx-community 4-bit" \
    '{"kv_bits":16,"invariant":true,"fast_lmhead":"off","ane":"off","dflash":"off","pld":"off"}' "" \
    "$MS --kv-bits 16 --invariant --ane-models off --fast-lmhead off --no-dflash --no-pld"
  rc mometal-default $g $d $c mometal $MOMC "mlx-community 4-bit" \
    '{"shipped_defaults":true,"dflash":"off","pld":"off"}' "" "$MS --no-dflash --no-pld"
  rc mometal-df $g $d $c mometal $MOMC "mlx-community 4-bit + RadixArk DFlash2 162f0a5" \
    '{"shipped_defaults":true,"dflash":"on","pld":"on (default)"}' "" "$MS --dflash $DF"
  local FS="$FIL serve $M --port {port} --max-seq {ctx} --no-keep-warm --ane-models off"
  rc filliptm-plain $g $d $c filliptm-qwen4-metal4 $FILC "mlx-community 4-bit" \
    "{\"kv_bits\":16,\"dflash\":\"off\",\"mtp\":\"off\",\"pld\":\"off\",\"ane\":\"off\",\"metal4\":\"${M4ENV:+off (MOMETAL_DISABLE_METAL4=1)}\"}" \
    "$M4ENV" "$FS --kv-bits 16 --no-dflash --mtp off --no-pld"
  rc filliptm-df $g $d $c filliptm-qwen4-metal4 $FILC "mlx-community 4-bit + RadixArk DFlash2 162f0a5" \
    "{\"kv_bits\":8,\"dflash\":\"on\",\"pld\":\"on\",\"ane\":\"off\",\"metal4\":\"${M4ENV:+off (MOMETAL_DISABLE_METAL4=1)}\"}" \
    "$M4ENV" "$FS --kv-bits 8 --dflash $DF"
}
log "start [${*:-speed streams}] $HOSTKIND; mometal $($MOM --version 2>&1 | head -1); filliptm $FILC; load $(sysctl -n vm.loadavg)"
for step in ${*:-speed streams}; do
  case $step in
    speed) for d in 2048 16384 65536; do modes 128 $d $d; done ;;
    # redo single speed rows (an outlier or a contended row): REDO_COMP="mometal-default:2048 ..."
    redo) for x in ${REDO_COMP:-}; do ONLY=${x%%:*} modes 128 "${x#*:}" "${x#*:}"; done ;;
    # the same for the 256-token stream rows (context = length + 512 as in streams): REDO_COMP256="mometal-default:2048"
    redo256) for x in ${REDO_COMP256:-}; do ONLY=${x%%:*} modes 256 "${x#*:}" $(( ${x#*:} + 512 )); done ;;
    # every mode at one length, e.g. the M5 Max 2K block redone under one exclusive lock (block.sh): BLOCK_LEN=2048
    block) modes 128 "${BLOCK_LEN:?}" "${BLOCK_LEN:?}" ;;
    streams)
      for d in 2048 16384; do
        c=$((d + 512))   # prompt (d - 256) + 256 tokens + margin; the decode path does not depend on the allocation
        modes 256 $d $c
        row eryth-g256-$d ./build/eryth --model "$M" --ids "$P/ids_$d.txt" --gen 256 ${NSG:+--nsg $NSG} --ctx $c --kv 16 \
          --warmup 1024 --out "$OUT/streams/eryth-g256_$d.ids" --quiet --results - --tag "$TAG-eryth-g256"
        row mlxvlm-g256-$d "$PY" tools/ref.py gen --model "$M" --ids "$P/ids_$d.txt" --gen 256 --bits 4 --warmup 1024 \
          --out "$OUT/streams/mlxvlm-g256_$d.ids" --tag "$TAG-mlxvlm-g256" --results -
      done
      # text streams re-encoded to ids with the model's tokenizer (round trip checked)
      for f in "$OUT"/streams/*-g256_*.txt; do
        "$PY" -c 'import sys; from tokenizers import Tokenizer; t=Tokenizer.from_file(sys.argv[1]); t=t if hasattr(t, "encode") else t.compile(); s=open(sys.argv[2]).read(); ids=t.encode(s, add_special_tokens=False).ids; ok=t.decode(ids, skip_special_tokens=False)==s; open(sys.argv[3],"w").write("\n".join(map(str,ids))+"\n"); print(sys.argv[2].split("/")[-1], len(ids), "roundtrip ok" if ok else "ROUNDTRIP MISMATCH")' \
          "$M/tokenizer.json" "$f" "${f%.txt}.ids" | tee -a "$OUT/driver.log"
      done ;;
  esac
done
log "comp done"
