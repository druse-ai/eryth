#!/bin/bash
# CLI regression checks (code review 2026-12-16: KV8 block keys, speculation limits, logit-dump indices, input and
# tuning validation, result-row JSON). Short GPU runs; set LOCK to serialize with other GPU work: each run is then a GPU
# job queued by tools/gpu_queue.py (a GPU job queue's `--bench` when installed, else `lockf -k $LOCK`).
# usage: tools/cli_check.sh MODEL_DIR IDS_FILE [NEW_EXE] [OLD_EXE]   (old exe optional: prints its behaviour for contrast)
# The checks up to "presets" run the raw engine (QW_PRESET=none). With ERYTH_CACHE (or ~/.cache/eryth) holding the MTP
# head the preset checks cover drafting too. ONLY=presets runs just those (and the greedy reference).
set -uo pipefail
export QW_PRESET=none
M=$1; I=$2; FIX=${3:-build/eryth}; BASE=${4:-}
T=$(mktemp -d -t cli_check)
source "$(dirname "$0")/gpu_queue.inc"
GPU_QUEUE_LOCKS=(); [ -n "${LOCK:-}" ] && GPU_QUEUE_LOCKS=("$LOCK")
gpu_queue cli_check; L=$(printf '%q ' "${GPU_QUEUE[@]}")   # $L: the same prefix, quoted for ok's eval
pass=0; fail=0
ok() { if eval "$2"; then echo "PASS $1"; pass=$((pass+1)); else echo "FAIL $1"; fail=$((fail+1)); fi; }
run() { "${GPU_QUEUE[@]}" "$@" --model $M --quiet --results - --warmup 0 > $T/last.out 2> $T/last.err; }
f() {  # fields of the last row: f preset settings.ctx ... (no quotes or brackets, so it also works inside ok's eval)
  tail -1 $T/last.out | python3 -c '
import functools, json, sys
r = json.loads(sys.stdin.read())
print(*[json.dumps(functools.reduce(lambda o, k: o[k], a.split("."), r)).strip("\"") for a in sys.argv[1:]])' "$@"
}
ok "selftest-bk8" "$L $FIX selftest-bk8 > $T/bk8.txt; r=\$?; cat $T/bk8.txt; [ \$r = 0 ]"
ok "selftest-spec" "$L $FIX selftest-spec > /dev/null"
ok "selftest-dist" "$L $FIX selftest-dist > /dev/null"
ok "selftest-snap" "$FIX selftest-snap > /dev/null"
ok "selftest-nan" "$L $FIX selftest-nan > /dev/null"
ok "selftest-presets" "$FIX selftest-presets > $T/ps.txt; r=\$?; cat $T/ps.txt; [ \$r = 0 ]"
run $FIX --ids $I --gen 16 --ctx 4096 --out $T/g_fix.txt --dump-logits $T/d_fix.txt
ok "logit dump: one row per token" "[ \$(wc -l < $T/d_fix.txt) -eq 16 ]"
ok "logit dump with --mtp K refused, no file" "! run $FIX --ids $I --gen 16 --mtp 1 --mtp-weights x --dump-logits $T/dx.txt && grep -q 'plain decoding only' $T/last.err && [ ! -e $T/dx.txt ]"
ok "logit dump with --df K refused" "! run $FIX --ids $I --gen 16 --dflash x --df 3 --dump-logits $T/dx.txt && grep -q 'plain decoding only' $T/last.err"
if [ "${ONLY:-}" != presets ]; then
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
# --tf of the engine's own greedy tokens picks them all: after 8 prompt tokens (below QW_PMIN: the prefill leaves its
# conv rows pending) and after 16 (batched prefill)
for n in 8 16; do
  tr -cs '0-9' '\n' < $I | grep . | head -$n > $T/p$n.txt
  run $FIX --ids $T/p$n.txt --gen 16 --ctx 4096 --out $T/gp$n.txt
  for w in 8 1; do
    run $FIX --ids $T/p$n.txt --ctx 4096 --tf $T/gp$n.txt --tf-out $T/tf.fvk --tf-width $w
    ok "--tf after $n prompt tokens, width $w: top-1 = greedy $(f top1_eq_tf)/16" "[ \"\$(f rows top1_eq_tf)\" = '16 16' ]"
  done
done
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
# without --results the row goes to stdout only
before=$(ls -l "$(dirname "$FIX")/../results.jsonl" 2>/dev/null)
"${GPU_QUEUE[@]}" $FIX --model $M --ids $I --gen 2 --ctx 4096 --warmup 0 --quiet > $T/last.out 2> $T/last.err
ok "no --results: no file written" "[ \"\$before\" = \"\$(ls -l \"\$(dirname \"\$FIX\")/../results.jsonl\" 2>/dev/null)\" ] && grep -q '\"kind\": \"eryth\"' $T/last.out"
# drafters (optional): DF=<drafter dir>, MTP=<MTP head of the model's bit width>; the output is plain greedy's
if [ -n "${MTP:-}" ]; then
  run $FIX --ids $I --gen 128 --ctx 4096 --out $T/p128.txt
  run $FIX --ids $I --gen 128 --ctx 4096 --mtp 3 --mtp-weights $MTP --out $T/m128.txt
  ok "--mtp 3 = greedy" "cmp -s $T/p128.txt $T/m128.txt"
  # drafter weights given without a width: the dump run decodes plainly, one row per token, the plain rows
  run $FIX --ids $I --gen 16 --ctx 4096 --mtp-weights $MTP --out $T/gm.txt --dump-logits $T/dm.txt
  ok "logit dump with --mtp-weights: plain, one row per token" "[ \$(wc -l < $T/dm.txt) -eq 16 ] && cmp -s $T/dm.txt $T/d_fix.txt && cmp -s $T/gm.txt $T/g_fix.txt"
  if [ -n "${DF:-}" ]; then
    run $FIX --ids $I --gen 16 --ctx 4096 --dflash $DF --mtp-weights $MTP --out $T/gd.txt --dump-logits $T/dd.txt
    ok "logit dump with --dflash: plain, one row per token" "[ \$(wc -l < $T/dd.txt) -eq 16 ] && cmp -s $T/dd.txt $T/d_fix.txt && cmp -s $T/gd.txt $T/g_fix.txt"
  fi
  if [ -n "${DF:-}" ]; then
    # auto mode hands a run over to the MTP head after its probe rounds; a short probe hands over at different points
    for p in 5 6 7 9 24; do
      QW_DFAUTOP=$p run $FIX --ids $I --gen 128 --ctx 4096 --dflash $DF --mtp-weights $MTP --draft auto --out $T/a128.txt
      ok "--draft auto, $p probe rounds ($(grep -o 'dflash_auto_pick\": \"[a-z]*' $T/last.out | cut -d'"' -f3)) = greedy" "cmp -s $T/p128.txt $T/a128.txt"
    done
  fi
fi
grep -h "note:" $T/last.err | head -1
fi
# presets: exact, balanced and fastest = plain greedy, max-context = plain greedy with kv 8, fast-lossy labelled lossy;
# flags win; rows say what ran
unset QW_PRESET
for p in exact balanced fastest; do
  run $FIX --ids $I --gen 16 --preset $p --out $T/p_$p.txt
  ok "--preset $p = plain greedy (draft $(f settings.draft settings.draft_max), ctx $(f ctx))" "cmp -s $T/p_$p.txt $T/g_fix.txt && [ \"\$(f preset settings.exact settings.kv_bits settings.ctx)\" = \"$p true 16 \$(f ctx)\" ]"
done
run $FIX --ids $I --gen 16 --preset none --kv 8 --ctx 4096 --out $T/g_kv8.txt
run $FIX --ids $I --gen 16 --preset max-context --out $T/p_max.txt
ok "--preset max-context = plain greedy with kv 8 (draft $(f settings.draft), ctx $(f ctx))" "cmp -s $T/p_max.txt $T/g_kv8.txt && [ \"\$(f settings.kv_bits settings.exact)\" = '8 false' ]"
run $FIX --ids $I --gen 16 --out $T/p_def.txt
ok "no --preset: balanced, named at startup" "[ \"\$(f preset)\" = balanced ] && grep -q 'preset balanced: drafts' $T/last.err && cmp -s $T/p_def.txt $T/g_fix.txt"
run $FIX --ids $I --gen 4 --preset balanced --mtp 0 --ctx 4096 --fast-rsplit 0
ok "explicit flags win over the preset" "[ \"\$(f settings.draft settings.ctx settings.rsplit settings.puniq)\" = 'none 4096 0 1' ] && [ \$(f settings.overrides | tr ',' '\\n' | wc -l) = 3 ]"
run $FIX --ids $I --gen 4 --dump-logits $T/d_def.txt
ok "a logit dump decodes plainly under the default preset" "[ \"\$(f settings.draft)\" = none ] && cmp -s $T/d_def.txt <(head -4 $T/d_fix.txt)"
ok "unknown preset rejected" "! run $FIX --ids $I --gen 2 --preset turbo && grep -q 'use fastest, balanced, fast-lossy' $T/last.err"
ok "presets lists all five, only fast-lossy lossy, its margin only where timed" "$FIX presets --model $M --json | python3 -c 'import json,sys; m=json.load(sys.stdin)[\"models\"][0]; ps=m[\"presets\"]; assert m[\"bits\"] in (4,8) and set(ps) == {\"fastest\",\"balanced\",\"fast-lossy\",\"max-context\",\"exact\"} and {n for n in ps if ps[n][\"lossy\"]} <= {\"fast-lossy\"} and ps[\"fast-lossy\"][\"fast_accept\"] == (2 if m[\"bits\"] == 4 and ps[\"balanced\"][\"draft\"] == \"mtp\" else 0)'"
want=$($FIX presets --model $M --json | python3 -c 'import json,sys; p=json.load(sys.stdin)["models"][0]["presets"]["fast-lossy"]; a="%g" % p["fast_accept"]; print("fast-lossy", str(p["lossy"]).lower(), str(p["exact"]).lower(), a, a)')
run $FIX --ids $I --gen 16 --preset fast-lossy
ok "--preset fast-lossy: balanced's drafter, the margin presets reports, LOSSY when lossy" "[ \"\$(f preset settings.lossy settings.exact settings.fast_accept fast_accept)\" = '$want' ] && { [ \"\$(f settings.lossy)\" = false ] || grep -q 'preset fast-lossy: .*LOSSY' $T/last.err; }"
run $FIX --ids $I --gen 4 --ctx 4096 --fast-accept 2 --spec 2
ok "--preset none with a margin: the startup log says LOSSY" "[ \"\$(f settings.lossy)\" = true ] && grep -q 'greedy output LOSSY' $T/last.err"
echo "cli tests: $pass pass, $fail fail"
rm -rf $T
[ $fail = 0 ]
