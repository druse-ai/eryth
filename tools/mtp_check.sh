#!/bin/bash
# MTP exactness: greedy tokens with MTP drafts (K = 1..3), with forced-wrong drafts (QW_MTP_WRONG=1 every draft,
# 2 a fixed pattern of them) and with the MTP head loaded but unused must equal plain greedy decode.
# usage: tools/mtp_check.sh MODEL_DIR MTP_WEIGHTS GEN IDS_FILE...   (run from the engine dir, under the GPU lock)
set -euo pipefail
export QW_PRESET=none  # each run names its own drafter
M=$1; W=$2; GEN=$3; shift 3
cd "$(dirname "$0")/.."
D=.scratch/check_mtp
mkdir -p "$D"
fail=0
run() {  # name, env..., -- args...
  local name=$1; shift
  env "$@" build/eryth --model "$M" --gen "$GEN" --warmup 0 --results - --quiet --out "$D/$name.txt" "${ARGS[@]}" \
    > "$D/$name.json" 2> "$D/$name.err" || { echo "FAIL $name (exit), see $D/$name.err"; fail=1; return; }
}
for IDS in "$@"; do
  B=$(basename "$IDS" .txt)
  ARGS=(--ids "$IDS"); run "${B}_plain" QW_X=0
  for cfg in "mtp0w:0:0" "mtp1:1:0" "mtp2:2:0" "mtp3:3:0" "mtp3wrong1:3:1" "mtp2wrong2:2:2" "mtp3wrong2:3:2"; do
    IFS=: read -r name k wrong <<< "$cfg"
    ARGS=(--ids "$IDS" --mtp-weights "$W"); [ "$k" -gt 0 ] && ARGS+=(--mtp "$k")
    run "${B}_$name" QW_MTP_WRONG="$wrong"
    [ -f "$D/${B}_$name.txt" ] || continue
    acc=$(python3 -c "import json,sys; r=json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]); print(r.get('drafted',0), r.get('accepted',0), r.get('accepted_at',''))" "$D/${B}_$name.json")
    if cmp -s "$D/${B}_plain.txt" "$D/${B}_$name.txt"; then echo "PASS $B $name  drafted/accepted $acc"
    else echo "FAIL $B $name: tokens differ from plain greedy"; fail=1; fi
  done
done
exit $fail
