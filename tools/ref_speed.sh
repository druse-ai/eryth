#!/bin/bash
# mlx-vlm greedy decode speed baseline, with and without MLX_MAX_MB_PER_BUFFER=2048 (machine sampled via bench.sh).
# usage: tools/ref_speed.sh MODEL_DIR GEN IDS_FILE...   (run from the engine dir)
# Env: PY = the mlx-vlm venv's python (default ../venv/bin/python); WARMUP = untimed warm-up prompt tokens (ref.py --warmup)
set -euo pipefail
M=$1; GEN=$2; shift 2
PY=${PY:-../venv/bin/python}
W=${WARMUP:+--warmup $WARMUP}
cd "$(dirname "$0")/.."
mkdir -p .scratch/check
for IDS in "$@"; do
  B=$(basename "$IDS" .txt)
  tools/bench.sh mlxvlm "$PY" tools/ref.py gen --model "$M" --ids "$IDS" --gen "$GEN" \
    --out .scratch/check/ref_$B.txt --tag default $W --results - | tail -1
  tools/bench.sh mlxvlm-mb2048 env MLX_MAX_MB_PER_BUFFER=2048 "$PY" tools/ref.py gen --model "$M" \
    --ids "$IDS" --gen "$GEN" --out .scratch/check/ref_${B}_mb2048.txt --tag mb2048 $W --results - | tail -1
done
