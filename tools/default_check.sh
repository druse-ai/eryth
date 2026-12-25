#!/bin/bash
# Fast exact decoding is the default (0.2.2): check that the default output is plain greedy decoding, with and without
# drafter weights found by the lookup (eryth drafters' cache dir, here a temporary one with links to the given files).
# Short GPU runs, each a GPU job queued by tools/gpu_queue.py when $LOCKS names lock files: a GPU job queue's `--bench` when
# installed, else `lockf -k` of every file in $LOCKS (outermost first).
# usage: tools/default_check.sh MODEL_DIR IDS_FILE MTP_FILE [DFLASH_DIR] [NEW_EXE] [OLD_EXE]
#   OLD_EXE: an earlier build whose plain decoding the new --exact-plain must reproduce (tokens and top-5 logits)
# env: GEN (128), CTX (4096), LOCKS (lock files shared with other GPU jobs; none by default), OUT (temp dir)
set -uo pipefail
M=$1; I=$2; MTP=$3; DF=${4:-}; NEW=${5:-build/eryth}; OLD=${6:-}
GEN=${GEN:-128}; CTX=${CTX:-4096}
T=${OUT:-$(mktemp -d -t default_check)}; mkdir -p "$T"
source "$(dirname "$0")/gpu_queue.inc"
GPU_QUEUE_LOCKS=(); for f in ${LOCKS:-}; do GPU_QUEUE_LOCKS+=("$f"); done
gpu_queue default_check; L=("${GPU_QUEUE[@]}")
pass=0; fail=0
ok() { if eval "$2"; then echo "PASS $1"; pass=$((pass+1)); else echo "FAIL $1"; fail=$((fail+1)); fi; }
mkcache() {  # $1: name; $2: mtp|df|both|none. The layout eryth drafters writes (ERYTH_CACHE), with links to the files
  local c=$T/cache-$1; rm -rf "$c"; mkdir -p "$c/mtp"
  [[ $2 == mtp || $2 == both ]] && ln -s "$MTP" "$c/mtp/$(basename "$MTP")"
  [[ ($2 == both || $2 == df) && -n $DF ]] && ln -s "$DF" "$c/dflash2"
  echo "$c"
}
# run NAME CACHE EXE ARGS...: one generation, row JSON in $T/NAME.row, tokens in $T/NAME.txt, stderr in $T/NAME.err
run() {
  local n=$1 c=$2 x=$3; shift 3
  ERYTH_CACHE=$c ${L[@]+"${L[@]}"} "$x" --model "$M" --ids "$I" --gen "$GEN" --ctx "$CTX" --warmup 0 --results - \
    --out "$T/$n.txt" "$@" > "$T/$n.row" 2> "$T/$n.err"
}
field() { python3 -c 'import json,sys; r=json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]); print(r.get(sys.argv[2]))' "$T/$1.row" "$2"; }
none=$(mkcache none none); mtp=$(mkcache mtp mtp); both=$(mkcache both both); dfo=$(mkcache df df)

run plain "$both" "$NEW" --exact-plain --quiet --dump-logits "$T/plain.top5"
ok "--exact-plain does not draft with drafters in the cache" "[ \"\$(field plain tokens_per_round)\" = None ]"
if [[ -n $OLD ]]; then
  run old "$none" "$OLD" --quiet --dump-logits "$T/old.top5"
  ok "--exact-plain == the old build's plain decoding (tokens, top-5 logits)" "cmp -s $T/old.txt $T/plain.txt && cmp -s $T/old.top5 $T/plain.top5"
fi
run nodraft "$none" "$NEW"
ok "default without drafter weights == plain tokens" "cmp -s $T/plain.txt $T/nodraft.txt"
ok "default without drafter weights prints the drafters hint once" "[ \$(grep -c '^eryth: no drafter weights found' $T/nodraft.err) = 1 ]"
run diag "$both" "$NEW" --quiet --dump-logits "$T/diag.top5"
ok "a logit-dump run looks no drafter up (tokens, top-5 logits == --exact-plain)" \
   "[ \"\$(field diag tokens_per_round)\" = None ] && cmp -s $T/plain.txt $T/diag.txt && cmp -s $T/plain.top5 $T/diag.top5"
run nodraftq "$none" "$NEW" --quiet
ok "--quiet silences the hint" "! grep -q '^eryth: no drafter weights found' $T/nodraftq.err"
run mtp "$mtp" "$NEW" --quiet
ok "default with the MTP head found == plain tokens ($(field mtp draft_choice), mtp $(field mtp mtp))" \
   "cmp -s $T/plain.txt $T/mtp.txt && [ \"\$(field mtp mtp)\" != 0 ]"
if [[ -n $DF ]]; then
  run both "$both" "$NEW" --quiet
  ok "default with MTP + DFlash found == plain tokens ($(field both draft_choice))" "cmp -s $T/plain.txt $T/both.txt"
fi
if [[ -n $DF ]]; then
  run dfonly "$dfo" "$NEW" --quiet
  ok "default with only DFlash found == plain tokens ($(field dfonly draft_choice), dflash $(field dfonly dflash))" \
     "cmp -s $T/plain.txt $T/dfonly.txt"
fi
run given "$none" "$NEW" --quiet --mtp-weights "$MTP"
ok "default with --mtp-weights only (no --mtp K) drafts and == plain tokens ($(field given draft_choice))" \
   "cmp -s $T/plain.txt $T/given.txt && [ \"\$(field given mtp)\" != 0 ]"
for n in plain nodraft diag mtp both dfonly given; do
  [[ -s $T/$n.row ]] && echo "  $n: $(python3 -c 'import json,sys; r=json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]); print({k: r.get(k) for k in ("decode_tps", "draft_choice", "mtp", "tokens_per_round", "gpu_ms_per_token")})' "$T/$n.row")"
done
echo "default_check: $pass passed, $fail failed (outputs in $T)"
[ "$fail" = 0 ]
