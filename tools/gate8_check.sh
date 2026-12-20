#!/bin/bash
# Check the 8-bit gate kernels: eryth on a uniform 4-bit snapshot and on its tools/regate8.py copy (the same weights,
# gates stored as 8-bit codes) must give identical tokens and logits, plain and drafted, short and long prompts.
#   tools/gate8_check.sh SRC_4BIT_DIR GATE8_DIR [WORKDIR]
# Needs build/eryth and the `tokenizers` package for tools/mkids.py (uv: `uv run --with tokenizers`).
set -euo pipefail
cd "$(dirname "$0")/.."
src=$1 g8=$2 w=${3:-.scratch/gate8_check}
mkdir -p "$w"
run_mkids() { if command -v uv >/dev/null; then uv run -q --with tokenizers python3 tools/mkids.py "$@"; else python3 tools/mkids.py "$@"; fi; }
[ -s "$w/ids_short.txt" ] || run_mkids --model "$src" --depth 200 --out "$w/ids_short.txt" src/engine_load.mm
[ -s "$w/ids_long.txt" ] || run_mkids --model "$src" --depth 3000 --out "$w/ids_long.txt" --allow-repeat src/engine_load.mm src/engine_prefill.mm
fail=0
for p in short long; do
  for m in src g8; do
    d=$src; [ $m = g8 ] && d=$g8
    build/eryth --model "$d" --ids "$w/ids_$p.txt" --gen 64 --exact-plain --quiet \
      --out "$w/$m-$p-plain.tok" --dump-logits "$w/$m-$p-plain.logits" > "$w/$m-$p-plain.json" 2> "$w/$m-$p-plain.log"
    build/eryth --model "$d" --ids "$w/ids_$p.txt" --gen 128 --quiet --out "$w/$m-$p-draft.tok" > "$w/$m-$p-draft.json" 2> "$w/$m-$p-draft.log"
  done
  grep -h 'gates:' "$w/g8-$p-plain.log" | head -1 || { echo "FAIL: $g8 did not load 8-bit gates"; fail=1; }
  for f in plain.tok plain.logits draft.tok; do
    if cmp -s "$w/src-$p-$f" "$w/g8-$p-$f"; then echo "same: $p $f"; else echo "DIFFERENT: $p $f"; fail=1; fi
  done
done
[ $fail = 0 ] && echo "gate8 check passed" || { echo "gate8 check FAILED"; exit 1; }
