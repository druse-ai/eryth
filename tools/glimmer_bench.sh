#!/bin/bash
# Muse Glimmer speed table: eryth and llama.cpp (llama-server on the same token ids, tools/llama_h2h.py ids) on one
# machine, at several prompt lengths, N rounds with the engine order rotated each round. Every row runs inside
# tools/rowguard.py under the GPU lock (idle, memory and thermal gates before it; foreign CPU, GPU and disk use
# during it marks it contended). A refused row (exit 75) is retried up to 3 times.
#
# usage: tools/glimmer_bench.sh MODEL_DIR PROMPTS_DIR OUT.jsonl
#   PROMPTS_DIR: ids_<length>.txt from tools/glimmer_prompts.py (Glimmer tokenizer, eryth-prompts-v1)
# env: LENGTHS ["2048 8192 16384 32768"], N [3], R0 [1] (first round number: resume a table), GEN [128], GGUF (Q4_K gguf; unset: eryth rows only),
#      LLAMA_BIN (llama.cpp build/bin), PY [python3], GPU_LOCK [~/.cache/gpu.lock], ERYTH_COMMIT [git HEAD],
#      ENGINES ["eryth llama"]
# Energy, always: tools/power_log.py logs SMC system power over the whole bench (no reading at the start: the bench
# stops), and each row gets "energy" over its decode window (decode_t0 to decode_t1) with tokens per joule.
# Each row: the engine's own result row plus "length", "round", "order", the host manifest
# (tools/glimmer_manifest.py) and rowguard's verdict ("rowguard"). Prefill and decode numbers are what each engine
# reports: eryth's prefill wall time of the whole prompt and decode tokens/s after the first token; llama-server's
# prompt_ms and predicted_per_second. Both warm up on the first 1,024 prompt tokens and decode GEN tokens greedily.
set -euo pipefail
M=${1:?model dir}; P=${2:?prompts dir}; OUT=${3:?out jsonl}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python3}; LOCK=${GPU_LOCK:-$HOME/.cache/gpu.lock}; GEN=${GEN:-128}; N=${N:-3}
COMMIT=${ERYTH_COMMIT:-$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)}
read -r -a ENG <<< "${ENGINES:-eryth llama}"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
"$PY" "$ROOT/tools/power_log.py" "$T/power.jsonl" --until-pid $$ &
sleep 2
if grep -q '"error"' "$T/power.jsonl" || ! grep -q '"power_w": [0-9]' "$T/power.jsonl"; then
  echo "no power reading (tools/power_log.py): $(head -1 "$T/power.jsonl")" >&2; exit 1
fi
row() {  # row ENGINE LENGTH ROUND ORDER
  local e=$1 L=$2 r=$3 o=$4 ids="$P/ids_$2.txt" try rc
  for try in 1 2 3; do
    rm -f "$T/row.json" "$T/info.json"
    if [ "$e" = eryth ]; then
      set +e
      lockf -k "$LOCK" "$PY" "$ROOT/tools/rowguard.py" "$T/info.json" "$ROOT/build/eryth" --model "$M" --ids "$ids" \
        --gen "$GEN" --ctx "$L" --out "$T/eryth_tokens_$L.txt" --results "$T/row.json" > "$T/stdout" 2> "$T/stderr"
      rc=$?; set -e
    else
      set +e
      lockf -k "$LOCK" "$PY" "$ROOT/tools/rowguard.py" "$T/info.json" "$PY" "$ROOT/tools/llama_h2h.py" ids \
        --bin "$LLAMA_BIN" --gguf "$GGUF" --ids "$ids" --ctx "$L" --gen "$GEN" --ref "$T/eryth_tokens_$L.txt" \
        > "$T/stdout" 2> "$T/stderr"
      rc=$?; set -e
      [ $rc = 0 ] && tail -1 "$T/stdout" > "$T/row.json"
    fi
    [ $rc = 75 ] && { echo "refused ($e $L round $r), retry $try" >&2; sleep 30; continue; }
    [ $rc != 0 ] && { echo "$e $L round $r failed ($rc):" >&2; tail -5 "$T/stderr" >&2; return 1; }
    sleep 1.5  # the power readings up to a second after the decode window (each is the SMC's average of the second before)
    "$PY" - "$T/row.json" "$T/info.json" "$T/manifest.json" "$e" "$L" "$r" "$o" "$T/power.jsonl" "$ROOT/tools" >> "$OUT" <<'EOF'
import json, sys
row_f, info_f, man_f, e, L, r, o, pw_f, tools = sys.argv[1:10]
sys.path.insert(0, tools)
import power_log
row = json.loads(open(row_f).read().strip().splitlines()[-1])
if "tokens_matched_vs_mlxvlm" in row:
    row["tokens_matched_vs_eryth"] = row.pop("tokens_matched_vs_mlxvlm")
row.update({"engine": e, "length": int(L), "round": int(r), "order": o, "host": json.load(open(man_f)),
            "rowguard": json.load(open(info_f))})
if "decode_t0" in row:
    en = power_log.energy_rows([json.loads(l) for l in open(pw_f) if l.strip()], row["decode_t0"], row["decode_t1"])
    n = row["decode_tps"] * row["decode_s"]
    row["energy"] = {**en, "decode_tokens": round(n), "tokens_per_j": round(n / en["energy_j"], 4) if en["energy_j"] else None,
                     "probe": "SMC system power (PSTR), tools/power_log.py"}
print(json.dumps(row))
EOF
    "$PY" "$ROOT/tools/glimmer_scrub_home.py" "$OUT" >&2  # home paths as ~ (published rows); prints what it changed
    tail -1 "$OUT" | "$PY" -c "import json,sys; d=json.loads(sys.stdin.read()); print(d['engine'], d['length'], d['round'], 'prefill', d.get('prefill_tps'), 'decode', d.get('decode_tps'), 'contended', d['rowguard'].get('contended'))" >&2
    return 0
  done
  echo "$e $L round $r refused 3 times" >&2; return 1
}
for L in ${LENGTHS:-2048 8192 16384 32768}; do
  "$PY" "$ROOT/tools/glimmer_manifest.py" "$M" "$P/ids_$L.txt" "$COMMIT" > "$T/manifest.json"
  for r in $(seq "${R0:-1}" "$N"); do
    k=$(( (r - 1) % ${#ENG[@]} ))
    order=("${ENG[@]:$k}" "${ENG[@]:0:$k}")
    for e in "${order[@]}"; do row "$e" "$L" "$r" "${order[*]}"; done
  done
done
