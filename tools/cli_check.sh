#!/bin/bash
# CLI regression checks (code review 2026-12-16: KV8 block keys, speculation limits, logit-dump indices, input and
# tuning validation, result-row JSON). Short GPU runs; set LOCK to serialize with other GPU work.
# usage: tools/cli_check.sh MODEL_DIR IDS_FILE [NEW_EXE] [OLD_EXE]   (old exe optional: prints its behaviour for contrast)
set -uo pipefail
M=$1; I=$2; FIX=${3:-build/eryth}; BASE=${4:-}
T=$(mktemp -d -t cli_check)
L=${LOCK:+lockf -k $LOCK}
pass=0; fail=0
ok() { if eval "$2"; then echo "PASS $1"; pass=$((pass+1)); else echo "FAIL $1"; fail=$((fail+1)); fi; }
run() { $L "$@" --model $M --quiet --results - --warmup 0 > $T/last.out 2> $T/last.err; }
ok "selftest-bk8" "$L $FIX selftest-bk8 > $T/bk8.txt; r=\$?; cat $T/bk8.txt; [ \$r = 0 ]"
ok "selftest-spec" "$L $FIX selftest-spec > /dev/null"
run $FIX --ids $I --gen 16 --ctx 4096 --out $T/g_fix.txt --dump-logits $T/d_fix.txt
if [ -n "$BASE" ]; then  # same tokens and top-5 logit values as the old build
  run $BASE --ids $I --gen 16 --ctx 4096 --out $T/g_base.txt --dump-logits $T/d_base.txt
  # values only: the old build broke ties in the top 5 arbitrarily, the new one by lowest id
  srt() { python3 -c 'import sys; [print(l.split()[0], *[x.split(":")[1] for x in l.split()[1:]]) for l in open(sys.argv[1])]' "$1"; }
  ok "greedy tokens + logit values identical to the old build" "cmp -s $T/g_base.txt $T/g_fix.txt && cmp -s <(srt $T/d_base.txt) <(srt $T/d_fix.txt)"
  run $BASE --ids $I --gen 2 --spec 3 --ctx 4096 --draft-test $T/g_fix.txt --out $T/s2_base.txt
  echo "  old build: gen=2 spec=3 emitted $(wc -l < $T/s2_base.txt | tr -d ' ') tokens"
fi
# speculation: gen=2 emits exactly 2 tokens (drafts always right via --draft-test)
run $FIX --ids $I --gen 2 --spec 3 --ctx 4096 --draft-test $T/g_fix.txt --out $T/s2_fix.txt
ok "fix gen=2 spec=3 emits 2 tokens" "[ \$(wc -l < $T/s2_fix.txt) = 2 ]"
for g in 3 5 16; do
  run $FIX --ids $I --gen $g --spec 3 --ctx 4096 --draft-test $T/g_fix.txt --out $T/s_fix.txt
  ok "fix gen=$g spec=3 emits $g tokens = greedy prefix" "[ \$(wc -l < $T/s_fix.txt) = $g ] && head -$g $T/g_fix.txt | cmp -s - $T/s_fix.txt"
done
# speculative logit dump: unique indices, same rows as the greedy dump
run $FIX --ids $I --gen 16 --spec 3 --ctx 4096 --draft-test $T/g_fix.txt --out $T/s_fix.txt --dump-logits $T/ds_fix.txt
if [ -n "$BASE" ]; then
  run $BASE --ids $I --gen 16 --spec 3 --ctx 4096 --draft-test $T/g_fix.txt --out $T/s_base.txt --dump-logits $T/ds_base.txt
  echo "  old build: spec dump has $(cut -d' ' -f1 $T/ds_base.txt | sort | uniq -d | wc -l | tr -d ' ') duplicate indices in $(wc -l < $T/ds_base.txt | tr -d ' ') rows"
fi
ok "fix spec dump == greedy dump (index by token, bit-identical rows)" "cmp -s $T/ds_fix.txt $T/d_fix.txt"
run $FIX --ids $I --gen 16 --spec 3 --ctx 4096 --draft-test $T/g_fix.txt:wrong --out $T/sw_fix.txt
ok "fix spec with wrong drafts = greedy" "cmp -s $T/sw_fix.txt $T/g_fix.txt"
# input validation
ok "gen 0 rejected" "! run $FIX --ids $I --gen 0 && grep -q 'gen must be' $T/last.err"
printf '1 2 x 3\n' > $T/bad1.txt; ok "malformed ids rejected" "! run $FIX --ids $T/bad1.txt --gen 2 && grep -q malformed $T/last.err"
printf '1 248320\n' > $T/bad2.txt; ok "out-of-range id rejected" "! run $FIX --ids $T/bad2.txt --gen 2 && grep -q outside $T/last.err"
printf '1, 2,3\n4\n' > $T/good.txt; ok "comma/space ids accepted" "run $FIX --ids $T/good.txt --gen 2 --ctx 4096"
ok "--ctx auto works" "run $FIX --ids $I --gen 4 --ctx auto && grep -q 'ctx auto' $T/last.err"
ok "QW_KS=0 rejected" "! QW_KS=0 run $FIX --ids $I --gen 2 && grep -q QW_KS $T/last.err"
ok "QW_HSPLIT=3 rejected" "! QW_HSPLIT=3 run $FIX --ids $I --gen 2 && grep -q QW_HSPLIT $T/last.err"
ok "QW_CMAX=0 rejected" "! QW_CMAX=0 run $FIX --ids $I --gen 2 && grep -q QW_CMAX $T/last.err"
ok "QW_QBK=16 rejected" "! QW_QBK=16 run $FIX --ids $I --gen 2 && grep -q QW_QBK $T/last.err"
ok "result row is valid JSON with an escaped tag" "run $FIX --ids $I --gen 2 --ctx 4096 --tag 'a\"b\\\\c' && tail -1 $T/last.out | python3 -c 'import json,sys; assert json.load(sys.stdin)[\"tag\"] == \"a\\\"b\\\\\\\\c\"'"
grep -h "note:" $T/last.err | head -1
echo "cli tests: $pass pass, $fail fail"
rm -rf $T
[ $fail = 0 ]
