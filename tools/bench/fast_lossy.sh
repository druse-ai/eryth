#!/bin/bash
# The fast-lossy preset against the default (balanced) on one Mac (docs/presets.md, "fast-lossy"):
#   identity  the default preset of this build and of OLD (an earlier build, e.g. origin/main): greedy tokens
#             (--gen 256) and the top-5 logit dump (--dump-logits, --gen 64) byte-identical, at every length
#   refs      --exact-plain reference streams (--gen 256), and the control: exact-plain teacher-forced on its own
#             stream must agree on every token
#   grid      REPS x LENGTHS x CONFIGS, order rotated each repeat, --gen 256, every row with --ref-tokens (first
#             divergence from exact-plain: tokens_matched_vs_ref), its stream kept, tag TAG/CONFIG-LENGTH-rREP. A
#             config that asks for a margin (fast-lossy, --fast-accept above 0) must give rows with settings.lossy
#             true: fast-lossy sets none at 8 bits, with DFlash or without a drafter, and would time balanced twice
#   quality   exact-plain teacher-forced (--tf) on each config's first stream: agree = positions where plain greedy
#             decoding picks the config's token (top1_eq_tf); every repeat's stream must equal the first, and a
#             config that asks for a margin needs grid's row of that stream, lossy
#   energy    REPS x CONFIGS rows of a long decode (the 2K prompt, --gen EGEN), order rotated: tokens per joule of the
#             whole row (load, warm-up, prefill, decode) from SMC system power, tag TAG/CONFIG-energy-rREP; rows must
#             be lossy as in grid
#   repeat    tools/lossy_repeat.py inside the GPU lock, per config with a --preset (its other flags passed on): CLI
#             and serve greedy streams identical across REPEAT_N runs, and independent of older requests, one JSON
#             line each in repeat.jsonl. It runs the shortest of LENGTHS from 4096 on: a prompt that wraps the DFlash
#             KV ring (2,048 positions). At 8 bits fast-lossy sets no margin: add a config with --fast-accept 2
# Rows: canonical prompt set (tools/prompts.py; a length-L prompt has L - 256 tokens), --ctx L + 1024 (room for
# 256 tokens), --warmup 1024, each through tools/bench.sh under
# tools/rowguard.py inside the GPU lock (tools/bench/rowlib.inc, locks.inc), retried up to TRIES times.
#
# usage: MODEL=<snapshot dir> [OLD=<earlier build/eryth>] OUT=<new dir> tools/bench/fast_lossy.sh [STEP...]
#   steps [identity refs grid quality]; env: LENGTHS [2048 16384], REPS [3], EGEN [2048], REPEAT_N [3], TRIES [3],
#   LOADMAX [2.5],
#   GATE_MAX [900], CONFIGS ["balanced fast-lossy"]; a config is a preset name, or NAME=ENV,ARGS (comma separated,
#   e.g. "fl-fmath=QW_FASTMATH=1,--preset,fast-lossy"), PROMPTS [.scratch/prompts/eryth-prompts-v1],
#   GPU_LOCKS (locks.inc). Drafter weights: found as the presets find them (ERYTH_CACHE).
# A config that sets an environment variable is a control (e.g. QW_DFADAPT=1, DFlash's adaptive width): its repeats
# are recorded, and may differ.
# Exit 0 only when every identity check passed, every expected row and quality line exists, and every non-control
# config repeated its greedy stream exactly.
set -uo pipefail
MODEL=${MODEL:?set MODEL to the model snapshot dir}; OUT=${OUT:?set OUT to a new output dir}
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
E=$R/build/eryth; OLD=${OLD:-}
LENGTHS=${LENGTHS:-2048 16384}; REPS=${REPS:-3}; EGEN=${EGEN:-2048}; REPEAT_N=${REPEAT_N:-3}; TRIES=${TRIES:-3}; LOADMAX=${LOADMAX:-2.5}; GATE_MAX=${GATE_MAX:-900}
CONFIGS=${CONFIGS:-balanced fast-lossy}
IGNORE_GATE='MTLCompilerService|ANECompilerService|node_exporter'
export IGNORE='lockf|fast_lossy|MTLCompilerService|ANECompilerService|node_exporter'
mkdir -p "$OUT"/{streams,ident,rowguard}; OUT=$(cd "$OUT" && pwd)
export RESULTS=$OUT/results.jsonl TAG=${TAG:-fast-lossy}
unset QW_PRESET  # the default preset is what the identity step checks; tools/bench.sh sets none for rows without --preset
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/driver.log"; }
BAD=()
bad() { BAD+=("$*"); log "FAIL $*"; }
# shellcheck source=locks.inc
source "$R/tools/bench/locks.inc"
# shellcheck source=rowlib.inc
source "$R/tools/bench/rowlib.inc"
PROMPTS=${PROMPTS:-.scratch/prompts/eryth-prompts-v1}
[[ -s $PROMPTS/ids_2048.txt ]] || python3 tools/prompts.py build --out "$PROMPTS" >> "$OUT/driver.log" 2>&1 || { log "no prompt set"; exit 1; }
PROMPTS=$(cd "$PROMPTS" && pwd)
python3 tools/prompts.py lookup $(for d in $LENGTHS; do echo "$PROMPTS/ids_$d.txt"; done) > /dev/null || { log "prompts not pinned"; exit 1; }
log "eryth $(git rev-parse --short HEAD 2>/dev/null || echo "(no git)") binary sha1 $(shasum "$E" | cut -c1-12)${OLD:+; old $(shasum "$OLD" | cut -c1-12)}; model $MODEL"
python3 -c 'import json, sys; sys.path.insert(0, "tools"); import machine_state; print(json.dumps(machine_state.host_facts("host")))' > "$OUT/host.json"
"$E" presets --model "$MODEL" > "$OUT/presets.txt" 2>&1

cfg() {  # cfg NAME: sets CENV and CARGS
  CENV=(); CARGS=()
  if [[ $1 == *=* ]]; then
    local IFS=,; read -ra parts <<< "${1#*=}"
    for x in "${parts[@]}"; do if [[ $x == [A-Z]*=* ]]; then CENV+=("$x"); else CARGS+=("$x"); fi; done
  else CARGS=(--preset "$1"); fi
}
cname() { echo "${1%%=*}"; }
wants_margin() {  # after cfg: the config asks for relaxed acceptance, so its output must be lossy
  local x p= m=
  for x in ${CENV[@]+"${CENV[@]}"}; do case $x in QW_PRESET=*) p=${x#*=} ;; QW_FASTACC=*) m=${x#*=} ;; esac; done
  for (( x = 0; x < ${#CARGS[@]}; x++ )); do
    case ${CARGS[x]} in --preset) p=${CARGS[x + 1]:-} ;; --fast-accept) m=${CARGS[x + 1]:-} ;; esac
  done
  if [[ -n $m ]]; then awk -v m="$m" 'BEGIN {exit !(m > 0)}'; else [[ $p == fast-lossy ]]; fi
}
lossy_row() {  # lossy_row LABEL: 0 when every row of that label in $RESULTS is lossy, 1 when one is not, 2 when there is none
  python3 -c 'import json, os, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()] if os.path.exists(sys.argv[1]) else []
rows = [r for r in rows if r.get("tag") == sys.argv[2]]
sys.exit(2 if not rows else 0 if all((r.get("settings") or {}).get("lossy") is True for r in rows) else 1)' "$RESULTS" "$TAG/$1"
}
run1() {  # run1 OUT CMD...: one unbenchmarked GPU run inside the lock; stdout to OUT.json, stderr to OUT.err
  local o=$1; shift
  ${LOCKS[@]+"${LOCKS[@]}"} "$@" > "$o.json" 2> "$o.err" < /dev/null
}

margin_held() {  # margin_held STEP LABEL, after cfg: 1, and a failure, when the config asks for a margin and its row is not lossy
  wants_margin || return 0
  lossy_row "$2"  # no row (2): reported at the end
  [[ $? != 1 ]] || { bad "$1 $2: the row is not lossy, so it times balanced; $1 stopped (8 bits: --fast-accept 2)"; return 1; }
}

identity() {
  [[ -n $OLD ]] || { log "identity: no OLD build given"; bad "identity not run"; return; }
  for d in $LENGTHS; do
    local I=$PROMPTS/ids_$d.txt
    for b in new old; do
      local X=$E; [[ $b == old ]] && X=$OLD
      run1 "$OUT/ident/$b-tok-$d" "$X" --model "$MODEL" --ids "$I" --gen 256 --ctx "$((d + 1024))" --warmup 0 --quiet \
        --out "$OUT/ident/$b-tok-$d.ids" --results - || bad "identity $b tokens $d: run failed"
      run1 "$OUT/ident/$b-top5-$d" "$X" --model "$MODEL" --ids "$I" --gen 64 --ctx "$((d + 1024))" --warmup 0 --quiet \
        --dump-logits "$OUT/ident/$b-top5-$d.txt" --results - || bad "identity $b top-5 $d: run failed"
    done
    local dr; dr=$(python3 -c 'import json,sys; r=json.loads(open(sys.argv[1]).read().splitlines()[-1]); print(r["preset"], r["settings"]["draft"], r["settings"]["draft_max"], r["settings"]["exact"])' "$OUT/ident/new-tok-$d.json")
    if cmp -s "$OUT/ident/new-tok-$d.ids" "$OUT/ident/old-tok-$d.ids" && [[ -s $OUT/ident/new-tok-$d.ids ]]; then
      log "identity $d: default tokens identical ($dr)"; else bad "identity $d: default tokens differ"; fi
    if cmp -s "$OUT/ident/new-top5-$d.txt" "$OUT/ident/old-top5-$d.txt" && [[ -s $OUT/ident/new-top5-$d.txt ]]; then
      log "identity $d: top-5 dumps identical ($(wc -l < "$OUT/ident/new-top5-$d.txt" | tr -d ' ') rows)"; else bad "identity $d: top-5 dumps differ"; fi
  done
}

refs() {
  for d in $LENGTHS; do
    local I=$PROMPTS/ids_$d.txt S=$OUT/streams/plain_$d.ids
    run1 "$OUT/streams/plain_$d" "$E" --model "$MODEL" --ids "$I" --gen 256 --ctx "$((d + 1024))" --warmup 0 --quiet --exact-plain \
      --preset exact --out "$S" --results - || bad "ref $d: run failed"
    run1 "$OUT/streams/plain_tf_$d" "$E" --model "$MODEL" --ids "$I" --ctx "$((d + 1024))" --exact-plain --preset exact --warmup 0 \
      --quiet --tf "$S" --tf-out /dev/null || bad "ref tf $d: run failed"
    local n; n=$(python3 -c 'import json,sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])["top1_eq_tf"])' "$OUT/streams/plain_tf_$d.json")
    if [[ $n == 256 ]]; then log "ref $d: exact-plain teacher-forced on its own stream agrees 256/256"
    else bad "ref $d: teacher-forcing control $n/256"; fi
  done
}

grid() {
  local cs=($CONFIGS) n rep i d c
  n=${#cs[@]}
  for (( rep = 1; rep <= REPS; rep++ )); do
    for d in $LENGTHS; do
      for (( i = 0; i < n; i++ )); do
        c=${cs[$(( (i + rep - 1) % n ))]}
        cfg "$c"
        local S=$OUT/streams/$(cname "$c")_${d}_r$rep.ids
        EVIDENCE=$S row "$(cname "$c")-$d-r$rep" env ${CENV[@]+"${CENV[@]}"} "$E" --model "$MODEL" \
          --ids "$PROMPTS/ids_$d.txt" --gen 256 --ctx "$((d + 1024))" --warmup 1024 --quiet --results - --tag "$TAG/$(cname "$c")-$d-r$rep" \
          --ref-tokens "$OUT/streams/plain_$d.ids" --out "$S" "${CARGS[@]}"
        margin_held grid "$(cname "$c")-$d-r$rep" || return
      done
    done
  done
}

quality() {
  local d c
  for d in $LENGTHS; do
    for c in $CONFIGS; do
      local S=$OUT/streams/$(cname "$c")_${d}_r1.ids Q=$OUT/streams/$(cname "$c")_tf_$d
      [[ -s $S ]] || { bad "quality $(cname "$c") $d: no stream"; continue; }
      cfg "$c"
      if wants_margin && ! lossy_row "$(cname "$c")-$d-r1"; then bad "quality $(cname "$c") $d: no lossy grid row for its stream"; continue; fi
      run1 "$Q" "$E" --model "$MODEL" --ids "$PROMPTS/ids_$d.txt" --ctx "$((d + 1024))" --exact-plain --preset exact --warmup 0 \
        --quiet --tf "$S" --tf-out /dev/null || { bad "quality $(cname "$c") $d: run failed"; continue; }
      python3 - "$Q.json" "$S" "$OUT/streams/plain_$d.ids" "$(cname "$c")" "$d" "$OUT"/streams/"$(cname "$c")"_${d}_r*.ids >> "$OUT/quality.jsonl" <<'EOF'
import json, sys
tf = json.loads(open(sys.argv[1]).read().splitlines()[-1])
ids = lambda p: [int(x) for x in open(p).read().split()]
s, ref = ids(sys.argv[2]), ids(sys.argv[3])
n = min(len(s), len(ref))
fd = next((i for i in range(n) if s[i] != ref[i]), n)
reps = [ids(p) == s for p in sys.argv[6:]]
print(json.dumps({"kind": "fast-lossy-quality", "config": sys.argv[4], "length": int(sys.argv[5]), "tokens": len(s),
                  "first_div": fd, "agree": tf["top1_eq_tf"], "rows": tf["rows"], "repeats_same_stream": sum(reps),
                  "repeats": len(reps)}))
EOF
      log "quality $(cname "$c") $d: $(tail -1 "$OUT/quality.jsonl")"
      (( ${#CENV[@]} )) || python3 -c 'import json,sys; q=json.loads(sys.argv[1]); sys.exit(q["repeats_same_stream"] != q["repeats"])' \
        "$(tail -1 "$OUT/quality.jsonl")" || bad "quality $(cname "$c") $d: a repeat gave a different greedy stream"
    done
  done
}

energy() {
  local cs=($CONFIGS) n rep i c
  n=${#cs[@]}
  local I=$PROMPTS/ids_2048.txt
  for (( rep = 1; rep <= REPS; rep++ )); do
    for (( i = 0; i < n; i++ )); do
      c=${cs[$(( (i + rep - 1) % n ))]}
      cfg "$c"
      row "$(cname "$c")-energy-r$rep" env ${CENV[@]+"${CENV[@]}"} "$E" --model "$MODEL" --ids "$I" --gen "$EGEN" \
        --ctx "$((2048 + EGEN + 1024))" --warmup 1024 --quiet --results - --tag "$TAG/$(cname "$c")-energy-r$rep" \
        --out "$OUT/streams/$(cname "$c")_energy_r$rep.ids" "${CARGS[@]}"
      margin_held energy "$(cname "$c")-energy-r$rep" || return
    done
  done
}

repeat() {
  local c d p x extra
  d=$(printf '%s\n' $LENGTHS | sort -n | awk '$1 >= 4096 {print; exit}')  # d - 256 tokens: past the 2,048-slot ring
  [[ -n $d ]] || { bad "repeat: no length of 4096 or more in LENGTHS ($LENGTHS), so no prompt wraps the DFlash ring"; return; }
  for c in $CONFIGS; do
    cfg "$c"; p=; extra=()
    for (( x = 0; x < ${#CARGS[@]}; x++ )); do
      if [[ ${CARGS[x]} == --preset ]]; then p=${CARGS[x + 1]}; x=$(( x + 1 )); else extra+=("${CARGS[x]}"); fi
    done
    [[ -n $p ]] || { log "repeat $(cname "$c"): no --preset, skipped"; continue; }
    if ${LOCKS[@]+"${LOCKS[@]}"} env ${CENV[@]+"${CENV[@]}"} python3 tools/lossy_repeat.py --exe "$E" --model "$MODEL" \
        --ids "$PROMPTS/ids_$d.txt" --preset "$p" --reps "$REPEAT_N" -- ${extra[@]+"${extra[@]}"} \
        > "$OUT/repeat_$(cname "$c").json" 2> "$OUT/repeat_$(cname "$c").err"; then
      log "repeat $(cname "$c") $d: identical"
    elif (( ${#CENV[@]} )); then log "repeat $(cname "$c") $d (control): streams differ"
    else bad "repeat $(cname "$c") $d: streams differ or the check failed (repeat_$(cname "$c").err)"; fi
    python3 -c 'import json,sys; r=json.loads(open(sys.argv[1]).read()); r["config"]=sys.argv[2]; print(json.dumps(r))' \
      "$OUT/repeat_$(cname "$c").json" "$(cname "$c")" >> "$OUT/repeat.jsonl" 2>/dev/null || true
  done
}

STEPS=${*:-identity refs grid quality}
for s in $STEPS; do log "step $s"; "$s"; done
# every expected clean row
for d in $LENGTHS energy; do for c in $CONFIGS; do for (( rep = 1; rep <= REPS; rep++ )); do
  [[ $d == energy && " $STEPS " == *" energy "* ]] || [[ $d != energy && " $STEPS " == *" grid "* ]] || continue
  python3 -c 'import json,sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
sys.exit(0 if any(r.get("tag") == sys.argv[2] and not r.get("contended") and r.get("decode_tps") for r in rows) else 1)' \
    "$RESULTS" "$TAG/$(cname "$c")-$d-r$rep" 2>/dev/null || bad "row $(cname "$c")-$d-r$rep missing or contended"
done; done; done
if (( ${#BAD[@]} )); then log "INCOMPLETE: ${#BAD[@]} problems"; printf '  %s\n' "${BAD[@]}" | tee -a "$OUT/driver.log"; exit 1; fi
log "done: $RESULTS, $OUT/quality.jsonl"
