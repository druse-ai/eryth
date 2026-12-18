#!/bin/bash
# MTP exactness: greedy tokens with MTP drafts (K = 1..3), with forced-wrong drafts (QW_MTP_WRONG=1 every draft,
# 2 a fixed pattern of them) and with the MTP head loaded but unused must equal plain greedy decode.
# The plain and "head loaded, unused" runs pass --exact-plain: without it eryth drafts by default with any drafter it
# finds (or with the head it was given), and the check would compare drafts with drafts. The --mtp K runs are explicit.
# Every run's row must say how it decoded: no draft_choice and 0 drafted tokens for the plain runs, draft_choice
# "explicit" and drafted tokens for the --mtp K runs.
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
  rm -f "$D/$name.txt" "$D/$name.json"
  env "$@" build/eryth --model "$M" --gen "$GEN" --warmup 0 --results - --quiet --out "$D/$name.txt" "${ARGS[@]}" \
    > "$D/$name.json" 2> "$D/$name.err" || { echo "FAIL $name (exit), see $D/$name.err"; fail=1; return; }
}
mode_ok() {  # mode_ok NAME K: the row's draft_choice and drafted count match the run (K = 0: plain)
  python3 -c '
import json, sys
r = json.loads(open(sys.argv[1]).read().strip().splitlines()[-1])
k, dc, dr = int(sys.argv[2]), r.get("draft_choice"), r.get("drafted", 0)
ok = (dc is None and not dr) if k == 0 else (dc == "explicit" and r.get("mtp") == k and dr > 0)
print("" if ok else "draft_choice %s, mtp %s, drafted %s" % (dc, r.get("mtp"), dr))
sys.exit(0 if ok else 1)' "$D/$1.json" "$2"
}
for IDS in "$@"; do
  B=$(basename "$IDS" .txt)
  ARGS=(--ids "$IDS" --exact-plain); run "${B}_plain" QW_X=0
  if [ -f "$D/${B}_plain.json" ] && ! why=$(mode_ok "${B}_plain" 0); then echo "FAIL $B plain: not a plain run ($why)"; fail=1; fi
  for cfg in "mtp0w:0:0" "mtp1:1:0" "mtp2:2:0" "mtp3:3:0" "mtp3wrong1:3:1" "mtp2wrong2:2:2" "mtp3wrong2:3:2"; do
    IFS=: read -r name k wrong <<< "$cfg"
    ARGS=(--ids "$IDS" --mtp-weights "$W"); if [ "$k" -gt 0 ]; then ARGS+=(--mtp "$k"); else ARGS+=(--exact-plain); fi
    run "${B}_$name" QW_MTP_WRONG="$wrong"
    [ -f "$D/${B}_$name.txt" ] || continue
    if ! why=$(mode_ok "${B}_$name" "$k"); then echo "FAIL $B $name: wrong decode mode ($why)"; fail=1; continue; fi
    acc=$(python3 -c "import json,sys; r=json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]); print(r.get('drafted',0), r.get('accepted',0), r.get('accepted_at',''))" "$D/${B}_$name.json")
    if cmp -s "$D/${B}_plain.txt" "$D/${B}_$name.txt"; then echo "PASS $B $name  drafted/accepted $acc"
    else echo "FAIL $B $name: tokens differ from plain greedy"; fail=1; fi
  done
done
exit $fail
