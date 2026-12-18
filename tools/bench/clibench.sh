#!/bin/bash
# One `<engine> bench` run (mometal, or filliptm's qwen4-metal4, which forked mometal's CLI) on a canonical prompt, as a
# JSON row on the last stdout line for tools/bench.sh. The prompt is the canonical prompt_<L>.txt passed with --raw
# (no chat frame added). Input identity: tokcheck/ (the engines' OWN tokenizer source, built as a CPU-only adapter)
# showed that tok.encode(prompt_<L>.txt, raw) == ids_<L>.txt token for token for both engines at 2K-256K
# (tokcheck/results.jsonl); this script also checks that the argv string equals the file byte for byte (the shell's
# $(cat) would drop trailing newlines) and that the engine's reported token count is L - 256.
#
# Output formats differ (parsed by clibench_parse.py, fixtures in tests/):
#   mometal d757431  "Prefill: N tok in X ms wall (Y tok/s | gpu Z ms)"  prefill tok/s = N / wall
#   filliptm 76923b3 "Prefill: N tok in X ms (Y tok/s)"                  X and Y are GPU time (cli_eval.cpp:516)
#   both             "Decode: N tok in X ms (Y tok/s | ...)"              wall (steady_clock), N tokens after the first
#
# usage: clibench.sh ENGINE_NAME BIN MODEL PROMPT_FILE LENGTH GEN [engine flags...]
# Env: TAG, CLIOUT (dir for raw output), LABEL
set -euo pipefail
NAME=$1 BIN=$2 MODEL=$3 PF=$4 L=$5 GEN=$6; shift 6
: "${CLIOUT:?}"; mkdir -p "$CLIOUT"
HERE=$(cd "$(dirname "$0")" && pwd)
o=$CLIOUT/${LABEL:-$NAME-$L}
PROMPT=$(cat "$PF")
argv_ok=false
[[ $(printf '%s' "$PROMPT" | shasum -a 256 | cut -c1-64) == $(shasum -a 256 < "$PF" | cut -c1-64) ]] && argv_ok=true
t0=$(python3 -c "import time; print(time.time())")
/usr/bin/time -l "$BIN" bench "$MODEL" --raw --prompt "$PROMPT" --gen-tokens "$GEN" --max-seq "$L" "$@" \
  > "$o.out" 2> "$o.err"
t1=$(python3 -c "import time; print(time.time())")
python3 "$HERE/clibench_parse.py" "$o.out" "$o.err" --t0 "$t0" --t1 "$t1" --engine "$NAME" --length "$L" --gen "$GEN" \
  --flags "$*" --prompt-file "$PF" --argv-equals-file "$argv_ok" --tokcheck "$HERE/tokcheck/results.jsonl"
