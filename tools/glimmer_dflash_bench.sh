#!/bin/bash
# Muse Glimmer DFlash 2 speed and exactness: plain greedy against drafted greedy (--dflash, adaptive width, verify
# bit-identical to plain decode, no prompt lookup: --fast-verify 0 --pld 0), the two
# interleaved per prompt and repeat (order rotated each repeat), every drafted output compared token for token with the plain one of its repeat.
# Usage: tools/glimmer_dflash_bench.sh MODEL_DIR DRAFTER_DIR PROMPTS_DIR OUT_DIR [REPS] [GEN] [NAMES]
#   PROMPTS_DIR holds <name>.txt prompt ids (tools/glimmer_prompts.py); NAMES: space-separated (default
#   "ids_2048 ids_8192 ids_16384 ids_32768"); REPS default 3, GEN default 256. GPU work runs under $GPU_LOCK
#   (lockf) when that is set; R0=N starts at repeat N (resuming a run into the same OUT_DIR, same build and
#   ERYTH_COMMIT). FAST=1 adds a third run per pair, "fast": drafted with --fast-verify 1 --pld 0 (tensor-op verify
#   passes, M5), compared with plain too but not guaranteed identical, so a difference there does not fail the run.
#   LLAMA_BIN (llama.cpp build/bin) + GGUF + DF_GGUF (the drafter's GGUF): adds a mode "llama<N>" per N in LLAMA_N
#   ["7 15"; set and empty: none]: llama-server on the same ids with --spec-type draft-dflash2 --spec-draft-n-max N (tools/llama_h2h.py ids),
#   compared with plain the same way (reported, does not fail the run). LLAMA_NG="N ..." adds "llamang<N>": the same
#   with --spec-type draft-dflash2,ngram-simple and LLAMA_NG_ARGS (ngram settings). PLD=N adds "pld": --dflash with
#   bit-identical verify and --pld N (prompt lookup), compared with plain the same way. BASE_MODES="plain" leaves
#   out the dflash run (default "plain dflash"). DEFAULT=1 adds "default":
#   --dflash with no other flags (the CLI's defaults).
#   ROWGUARD=1: every run under tools/rowguard.py (idle and thermal gates before it, foreign load during it; a refused
#   start is retried 3 times), its verdict added to the run's row as "rowguard". PY: the Python for it [python3].
#   LLAMA_PLAIN=1 (with LLAMA_BIN) adds "plain_llama": llama-server without drafting. POWER=1: tools/power_log.py
#   logs system power over the bench into OUT_DIR/power_<start>.jsonl (fails closed: no reading, no bench), and
#   glimmer_dflash_rows.py adds each run's decode energy and tokens per joule.
# Writes OUT_DIR/{manifest.json, drafter_sha256.txt, rows.jsonl (one row per run, tag "<name> r<rep> plain|dflash"),
# <name>_r<rep>_<mode>.txt}; prints a line per pair and exits 1 if a dflash or pld output differs from plain.
set -euo pipefail
M=${1:?model dir}; DF=${2:?drafter dir}; P=${3:?prompts dir}; OUT=${4:?out dir}
REPS=${5:-3}; GEN=${6:-256}; NAMES=${7:-"ids_2048 ids_8192 ids_16384 ids_32768"}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
E=$ROOT/build/eryth
mkdir -p "$OUT"
PY=${PY:-python3}
run() { if [ -n "${GPU_LOCK:-}" ]; then lockf -k "$GPU_LOCK" "$@"; else "$@"; fi; }
guarded() {  # guarded CMD...: run, under rowguard with ROWGUARD=1 (its verdict then goes into the last row)
  [ "${ROWGUARD:-0}" = 1 ] || { run "$@"; return; }
  local try rc
  for try in 1 2 3; do
    rm -f "$OUT/guard.json"
    set +e; run "$PY" "$ROOT/tools/rowguard.py" "$OUT/guard.json" "$@"; rc=$?; set -e
    [ $rc = 75 ] && { echo "refused, retry $try" >&2; sleep 30; continue; }
    [ $rc = 0 ] || return $rc
    "$PY" - "$OUT/rows.jsonl" "$OUT/guard.json" <<'PYEOF2'
import json, sys
rows = open(sys.argv[1]).read().strip().split("\n")
last = json.loads(rows[-1])
last["rowguard"] = json.load(open(sys.argv[2]))
rows[-1] = json.dumps(last)
open(sys.argv[1], "w").write("\n".join(rows) + "\n")
PYEOF2
    rm -f "$OUT/guard.json"
    return 0
  done
  echo "refused 3 times" >&2; return 1
}
llama_args() {  # llama<N> or llamang<N>: llama-server's drafting flags
  case $1 in
    plain_llama) echo "" ;;
    llamang*) echo "-md $DF_GGUF --spec-type draft-dflash2,ngram-simple --spec-draft-n-max ${1#llamang} ${LLAMA_NG_ARGS:-}" ;;
    *) echo "-md $DF_GGUF --spec-type draft-dflash2 --spec-draft-n-max ${1#llama}" ;;
  esac
}
COMMIT=${ERYTH_COMMIT:-$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)}
first=$(echo "$NAMES" | awk '{print $1}')
python3 "$ROOT/tools/glimmer_manifest.py" "$M" "$P/$first.txt" "$COMMIT" > "$OUT/manifest.json"
shasum -a 256 "$DF"/*.safetensors "$DF/config.json" ${DF_GGUF:+"$DF_GGUF"} > "$OUT/drafter_sha256.txt"
if [ "${POWER:-0}" = 1 ]; then
  PL="$OUT/power_$(date +%s).jsonl"
  "$PY" "$ROOT/tools/power_log.py" "$PL" --until-pid $$ &
  sleep 2
  if grep -q '"error"' "$PL" || ! grep -q '"power_w": [0-9]' "$PL"; then echo "POWER=1: no power reading ($PL)" >&2; exit 1; fi
fi
fail=0
for r in $(seq "${R0:-1}" "$REPS"); do
  for n in $NAMES; do
    ms=(${BASE_MODES:-plain dflash}); [ "${FAST:-0}" = 1 ] && ms+=(fast); [ -n "${LLAMA_BIN:-}" ] && for k in ${LLAMA_N-7 15}; do ms+=("llama$k"); done
    [ -n "${LLAMA_BIN:-}" ] && for k in ${LLAMA_NG:-}; do ms+=("llamang$k"); done
    [ -n "${LLAMA_BIN:-}" ] && [ "${LLAMA_PLAIN:-0}" = 1 ] && ms+=(plain_llama)
    [ -n "${PLD:-}" ] && ms+=(pld)
    [ "${DEFAULT:-0}" = 1 ] && ms+=(default)
    for i in "${!ms[@]}"; do  # order rotated by repeat
      mode=${ms[$(((i + r - 1) % ${#ms[@]}))]}
      a=()
      [ "$mode" = dflash ] && a=(--dflash "$DF" --df 15 --fast-verify 0 --pld 0)
      [ "$mode" = fast ] && a=(--dflash "$DF" --df 15 --fast-verify 1 --pld 0)
      [ "$mode" = pld ] && a=(--dflash "$DF" --df 15 --fast-verify 0 --pld "$PLD")
      [ "$mode" = default ] && a=(--dflash "$DF")
      if [ "${mode#llama}" != "$mode" ] || [ "$mode" = plain_llama ]; then
        guarded "$PY" "$ROOT/tools/llama_h2h.py" ids --bin "$LLAMA_BIN" --gguf "$GGUF" --ids "$P/$n.txt" --gen "$GEN" \
          --ctx $(( $(wc -w < "$P/$n.txt") + GEN + 256 )) --out "$OUT/${n}_r${r}_$mode.txt" --results "$OUT/rows.jsonl" \
          --tag "$n r$r $mode" --extra "$(llama_args "$mode")" \
          > /dev/null 2> "$OUT/stderr.log"
        continue
      fi
      guarded "$E" --model "$M" --ids "$P/$n.txt" --gen "$GEN" ${a[@]+"${a[@]}"} --out "$OUT/${n}_r${r}_$mode.txt" \
        --results "$OUT/rows.jsonl" --tag "$n r$r $mode" > /dev/null 2> "$OUT/stderr.log"
    done
    s=""
    if [ -f "$OUT/${n}_r${r}_dflash.txt" ]; then
      if cmp -s "$OUT/${n}_r${r}_plain.txt" "$OUT/${n}_r${r}_dflash.txt"; then s=identical; else s=DIFFER; fail=1; fi
    fi
    if [ "${FAST:-0}" = 1 ]; then
      if cmp -s "$OUT/${n}_r${r}_plain.txt" "$OUT/${n}_r${r}_fast.txt"; then f=identical; else f=differs; fi
      s="$s, fast $f"
    fi
    for m in "${ms[@]}"; do
      case $m in plain|dflash|fast) continue ;; esac
      if cmp -s "$OUT/${n}_r${r}_plain.txt" "$OUT/${n}_r${r}_$m.txt"; then f=identical
      elif [ "$m" = pld ]; then f=DIFFER; fail=1; else f=differs; fi
      s="$s, $m $f"
    done
    echo "$n r$r: $s"
  done
done
rm -f "$OUT/stderr.log"
exit $fail
