#!/bin/bash
# Run eryth on a prompt (machine sampled via bench.sh), then teacher-force its tokens through mlx-vlm.
# Both rows (speed+state, correctness) go to $RESULTS, default .scratch/results.jsonl (RESULTS=results.jsonl to publish).
# usage: tools/check.sh LABEL MODEL_DIR IDS_FILE GEN [extra eryth args...]   (run from the engine dir, venv at ../venv)
set -euo pipefail
LABEL=$1; M=$2; IDS=$3; GEN=$4; shift 4
cd "$(dirname "$0")/.."
mkdir -p .scratch/check
B=$(basename "$IDS" .txt)
OUT=.scratch/check/${B}_${LABEL}.txt
REF=.scratch/check/ref_$B.txt
EXTRA=()
[ -f "$REF" ] && EXTRA=(--ref-tokens "$REF")
ROW=$(tools/bench.sh "$LABEL" ./build/eryth --model "$M" --ids "$IDS" --gen "$GEN" --out "$OUT" --quiet --results - \
      --tag "$LABEL" ${EXTRA[@]+"${EXTRA[@]}"} "$@" | tail -1)
echo "$ROW"
RID=$(echo "$ROW" | python3 -c 'import json,sys; print(json.load(sys.stdin)["run_id"])')
../venv/bin/python tools/ref.py logits --model "$M" --ids "$IDS" --tokens "$OUT" --top "${OUT%.txt}_tf.txt" \
  --run-id "$RID" --results "${RESULTS:-.scratch/results.jsonl}" 2>/dev/null | tail -1
