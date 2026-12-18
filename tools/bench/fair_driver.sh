#!/bin/bash
# Fairness reruns (asked 2026-12-17 ~12:00, after the first competitor rows): every competitor in its own README's
# recommended configuration (sources in the comments of recmodes and exactmodes below), next to the earlier rows,
# which stay as their own settings variant.
#   rec      : HTTP server rows (race_client.py, canonical ids, 128 tokens) at 2K/16K/64K in the recommended modes
#   streams  : 256-token greedy streams at 2K/16K in the same modes, plus each engine's own no-speculation stream with
#              the same KV/ANE settings, so DFlash can be checked against its own plain greedy output
#   cli      : the engines' own `bench` CLI path (their README's "CLI" numbers) on the canonical prompt text
#   q40      : bartowski Q4_0 (32.17 GB, the GGUF closest in size and bits/weight to MLX 4-bit): llama-bench and the
#              canonical ids through llama-server, 2K/16K/64K
#   llfast   : llama.cpp's speculative modes through llama-server on the canonical ids (tools/llama_h2h.py ids):
#              draft-mtp with unsloth's MTP/mtp-Q8_0.gguf, n-max 2 (unsloth MTP/README.md "Use with llama.cpp") and
#              draft-dflash2 with unsloth's MTP/dflash-Q8_0.gguf, n-max 7 (llama.cpp docs/speculative.md:96-97), target
#              UD-Q4_K_M; speed 2K/16K/64K, 256-token streams at 2K/16K for both and for plain llama-server
#   mlxfast  : mlx-vlm with a drafter (mlxspec.py): DFlash2 (RadixArk) and MTP (mlx-vlm's own drafter from
#              mlxvlm_mtp_split.py; mlx-vlm 0.8.5 refused the DFlash2 drafter, see mlxspec.skip-dflash); speed
#              2K/16K/64K, streams at 2K/16K for both and for no draft
# Every row through tools/bench.sh (machine state), gated, up to 3 tries while contended, inside the GPU lock(s).
#
#   exact    : (asked 2026-12-17 ~14:10) each competitor's exact configuration, and the same with its DFlash drafter
#              (both claim lossless speculation), at 2K/16K/64K, 128 tokens and 256-token streams:
#              mometal `--kv-bits 16 --invariant --ane-models off --no-dflash --no-pld` (GUARANTEES.md "Default Quality
#              Budget": --invariant turns off FastLmHead and ANE-Split, --ane-models off the w8a8 ANE prefill);
#              filliptm `--kv-bits 16 --ane-models off --no-dflash --mtp off --no-pld` (no FastLmHead in its tree;
#              ANE input projections are its only approximate path besides KV8). The streams give the first divergence
#              of each lossy plain / DFlash mode from the engine's own exact greedy output, and token agreement with
#              eryth's exact plain stream.
#   smoke    : one 32-token row per new fast mode at 2K (TRIES=1), results in out/FAIR/smoke.jsonl, never tabulated
#   llrc     : every llama-server cell again through race_client.py (client clock), after a preflight of the build
# Rows run through rowlib.inc (memory gate, tools/rowguard.py: GPU idle before start, contention by process id).
#
# usage: HOSTKIND=m4max|m4pro|m5max W=<work dir> MODEL4=<snapshot> tools/bench/fair_driver.sh [smoke rec streams cli
#        llfast mlxfast q40 exact llrc thermredo | llq4km | mlxvlm | redo]   (no steps: smoke rec streams cli llfast
#        mlxfast q40; settings: env.inc)
set -uo pipefail
source "$(dirname "$0")/env.inc"
cd "$R"
OUT=$W/out/FAIR; mkdir -p "$OUT/streams" "$OUT/cli"
export RESULTS=$OUT/results.jsonl
export TAG=canon-0.2.1-$HOSTKIND-2026-12-17-fair
# ANECompilerService/ANEStorageMaintainer: compile and store the engines' own ANE models (they run on our behalf)
export IGNORE='mometal|qwen4-metal4|race_client|lockf|fair_driver|clibench|llama-bench|llama-server|llama_h2h|mlxspec|MTLCompilerService|ANECompilerService|ANEStorageMaintainer|node_exporter'
LOADMAX=${LOADMAX:-2.5}; TRIES=${TRIES:-3}; GATE_MAX=${GATE_MAX:-900}; IGNORE_GATE='MTLCompilerService|ANECompilerService|node_exporter'
GQ4=$G/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf; [[ -f $GQ4 ]] || GQ4=$G/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
GMTP=$G/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf; GDF=$G/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf
Q40=${Q40:-$G/Qwen4-35B-A3B-Q4_0.gguf}
MTPDRAFT=${MTPDRAFT:-$W/mtpdraft}   # mlxspec.py --draft for the mtp rows (unused there: mlxspec.py reads its mtpdir)
MOMC=d757431; FILC=76923b3
LOGF=$OUT/driver.log
log() { echo "$(date '+%F %T') $*" | tee -a "$LOGF"; }
source "$H/rowlib.inc"
rc() {  # rc NAME GEN LEN CTX ENGINE COMMIT WEIGHTS SETTINGS SERVERCMD
  local name=$1 gen=$2 d=$3 ctx=$4 sfx=""; (( gen != 128 )) && sfx="-g$gen"
  [[ -n ${ONLY:-} && $name != "$ONLY" ]] && return 0
  EVIDENCE="$OUT/streams/$name${sfx}_$d.log $OUT/streams/$name${sfx}_$d.txt" \
    row "$name$sfx-$d" "$PY" "$H/race_client.py" --engine "$5" --commit "$6" --weights "$7" --settings "$8" \
    --env "" --server-cmd "${9//\{ctx\}/$ctx}" --ids "$P/ids_$d.txt" --gen "$gen" --tokenizer "$M/tokenizer.json" \
    --log "$OUT/streams/$name${sfx}_$d.log" --out "$OUT/streams/$name${sfx}_$d.txt" --tag "$TAG" --label "$name$sfx"
}
W4="mlx-community 4-bit"; WD="mlx-community 4-bit + RadixArk DFlash2 162f0a5"
# Recommended configurations. mometal docs/qwen4.md:46 "Default (mometal serve qwen4 --ane-unaligned)" = ANE prefill
# where calibrated (M4 Max only) + DFlash 2 + KV8, FastLmHead auto, PLD on. filliptm scripts/launch.py:94-115:
# --kv-bits 8 and --dflash <dir> (or --no-dflash --mtp off for its plain launch), engine defaults otherwise (ANE input
# projections on when RAM allows, Metal 4 NAX on M5 with automatic Metal 3 fallback on M1-M4). --max-seq is set to
# the row's context (mometal's Qwen4 default is 32,768); keep-warm stays at its default (on).
recmodes() {  # recmodes GEN LEN CTX [nospec]
  local g=$1 d=$2 c=$3 ns=${4:-}
  local MS="$MOM serve $M --port {port} --max-seq {ctx} --ane-unaligned"
  local FS="$FIL serve $M --port {port} --max-seq {ctx} --kv-bits 8"
  rc mometal-rec-df $g $d $c mometal $MOMC "$WD" '{"recommended":"docs/qwen4.md:46","kv_bits":8,"ane":"auto + --ane-unaligned","dflash":"on","pld":"on","fast_lmhead":"auto"}' \
    "$MS --dflash $DF"
  rc filliptm-rec-df $g $d $c filliptm-qwen4-metal4 $FILC "$WD" '{"recommended":"scripts/launch.py:94-115 (README:63)","kv_bits":8,"ane":"default","metal4":"default","dflash":"on","pld":"on (default)"}' \
    "$FS --dflash $DF"
  rc filliptm-rec-plain $g $d $c filliptm-qwen4-metal4 $FILC "$W4" '{"recommended":"scripts/launch.py:106-107 (README:69)","kv_bits":8,"ane":"default","metal4":"default","dflash":"off","mtp":"off","pld":"on (default)"}' \
    "$FS --no-dflash --mtp off"
  if [[ -n $ns ]]; then  # each engine's own greedy reference: same KV/ANE as its DFlash mode, no speculation at all
    rc mometal-rec-nospec $g $d $c mometal $MOMC "$W4" '{"reference_for":"mometal-rec-df","kv_bits":8,"ane":"auto + --ane-unaligned","dflash":"off","pld":"off","fast_lmhead":"auto"}' \
      "$MS --no-dflash --no-pld"
    rc filliptm-rec-nospec $g $d $c filliptm-qwen4-metal4 $FILC "$W4" '{"reference_for":"filliptm-rec-df","kv_bits":8,"ane":"default","metal4":"default","dflash":"off","mtp":"off","pld":"off"}' \
      "$FS --no-dflash --mtp off --no-pld"
  fi
}
exactmodes() {  # exactmodes GEN LEN CTX: exact plain first (the reference), then exact + DFlash, per engine
  local g=$1 d=$2 c=$3
  local MX="$MOM serve $M --port {port} --max-seq {ctx} --kv-bits 16 --invariant --ane-models off --no-pld"
  local FX="$FIL serve $M --port {port} --max-seq {ctx} --kv-bits 16 --ane-models off --mtp off --no-pld"
  rc mometal-exact $g $d $c mometal $MOMC "$W4" '{"exact":true,"kv_bits":16,"invariant":"on (FastLmHead off, ANE-Split off)","ane":"off","dflash":"off","pld":"off","source":"GUARANTEES.md Default Quality Budget"}' \
    "$MX --no-dflash"
  rc mometal-exact-df $g $d $c mometal $MOMC "$WD" '{"exact_target":true,"kv_bits":16,"invariant":"on","ane":"off","dflash":"on","pld":"off","claim":"GUARANTEES.md:10 speculative verification matches exact target greedy"}' \
    "$MX --dflash $DF"
  rc filliptm-exact $g $d $c filliptm-qwen4-metal4 $FILC "$W4" '{"exact":true,"kv_bits":16,"ane":"off","fast_lmhead":"none in this tree","dflash":"off","mtp":"off","pld":"off"}' \
    "$FX --no-dflash"
  rc filliptm-exact-df $g $d $c filliptm-qwen4-metal4 $FILC "$WD" '{"exact_target":true,"kv_bits":16,"ane":"off","dflash":"on","mtp":"off","pld":"off","claim":"README.md:94 100% lossless"}' \
    "$FX --dflash $DF"
}
llrow() {  # llrow NAME GEN LEN CTX EXTRA
  local name=$1 gen=$2 d=$3 c=$4 extra=$5 sfx=""; (( gen != 128 )) && sfx="-g$gen"
  [[ -n ${ONLY:-} && $name != "$ONLY" ]] && return 0
  EVIDENCE="$OUT/streams/$name${sfx}_$d.ids $OUT/streams/$name${sfx}_$d.log" \
  row "$name$sfx-$d" python3 tools/llama_h2h.py ids --bin "$LB" --gguf "${GG:-$GQ4}" --ids "$P/ids_$d.txt" --ctx "$c" --gen "$gen" \
    --extra "$extra" --out "$OUT/streams/$name${sfx}_$d.ids" --log "$OUT/streams/$name${sfx}_$d.log"
}
llmodes() {  # llmodes GEN LEN CTX: the paired plain control first, then both speculative modes, same session
  llrow llama-plain "$1" "$2" "$3" ""
  llrow llama-mtp "$1" "$2" "$3" "-md $GMTP --spec-type draft-mtp --spec-draft-n-max 2"
  llrow llama-dflash2 "$1" "$2" "$3" "-md $GDF --spec-type draft-dflash2 --spec-draft-n-max 7"
}
mlxrow() {  # mlxrow NAME GEN LEN ARGS...
  local name=$1 gen=$2 d=$3 sfx=""; shift 3; (( gen != 128 )) && sfx="-g$gen"
  [[ -n ${ONLY:-} && $name != "$ONLY" ]] && return 0
  EVIDENCE="$OUT/streams/$name${sfx}_$d.ids" \
  row "$name$sfx-$d" "$PY" "$H/mlxspec.py" --model "$M" --ids "$P/ids_$d.txt" --gen "$gen" --warmup 1024 \
    --out "$OUT/streams/$name${sfx}_$d.ids" --tag "$TAG" --label "$name$sfx" "$@"
}
mlxmodes() {  # mlxmodes GEN LEN: the paired no-draft control (same script, same timing) first, then both drafters
  mlxrow mlxvlm-nodraft "$1" "$2" --draft none
  mlxrow mlxvlm-dflash2 "$1" "$2" --draft "$DF" --kind dflash
  mlxrow mlxvlm-mtp "$1" "$2" --draft "$MTPDRAFT" --kind mtp --mtp-file "$MTPW"
}
# llama-server through race_client.py (asked 18:20): the llama-server-ids rows timed prefill and decode with the
# server's own timings; these rows time each phase on the client (time to first streamed token, first to last token),
# like every other server row, and keep the server's timings next to them. Same server flags as tools/llama_h2h.py ids
# (-fa on -ngl 99 -b 2048 -ub 512 f16 KV, 1 slot, perf-core threads), same GGUFs, same canonical ids, greedy, cache
# off, EOS ignored; warm-up = race_client's (ids[1:1025], 8 tokens).
LTH=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 4)
LLC=$(git -C "$LB/../.." rev-parse --short HEAD 2>/dev/null)
lrc() {  # lrc NAME GEN LEN CTX GGUF EXTRA
  local name=$1 gen=$2 d=$3 c=$4 gg=$5 extra=$6 sfx=""; (( gen != 128 )) && sfx="-g$gen"
  [[ -n ${ONLY:-} && $name != "$ONLY" ]] && return 0
  local sc="$LB/llama-server -m $gg -c $c -fa on -np 1 --host 127.0.0.1 --port {port} --no-webui -t $LTH -ngl 99 -b 2048 -ub 512 -ctk f16 -ctv f16${extra:+ $extra}"
  EVIDENCE="$OUT/streams/$name${sfx}_$d.log $OUT/streams/$name${sfx}_$d.txt" \
    row "$name$sfx-$d" "$PY" "$H/race_client.py" --engine llama.cpp --commit "$LLC" --weights "$(basename "$gg")" \
    --settings '{"fa":"on","ngl":99,"n_batch":2048,"n_ubatch":512,"kv":"f16","slots":1,"temperature":0,"cache_prompt":false,"ignore_eos":true}' \
    --extra-body '{"ignore_eos": true}' --server-cmd "$sc" --ids "$P/ids_$d.txt" --gen "$gen" --tokenizer "$M/tokenizer.json" \
    --log "$OUT/streams/$name${sfx}_$d.log" --out "$OUT/streams/$name${sfx}_$d.txt" --tag "$TAG" --label "$name$sfx" \
    --row-extra "{\"kind\": \"llama-server-rc\", \"gguf\": \"$(basename "$gg")\", \"llama_commit\": \"$LLC\", \"extra_args\": \"${extra}\", \"ctx\": $c}"
}
lrcmodes() {  # lrcmodes GEN LEN CTX: plain control, then both llama.cpp drafters, as llmodes
  lrc llamarc-plain "$1" "$2" "$3" "$GQ4" ""
  lrc llamarc-mtp "$1" "$2" "$3" "$GQ4" "-md $GMTP --spec-type draft-mtp --spec-draft-n-max 2"
  lrc llamarc-dflash2 "$1" "$2" "$3" "$GQ4" "-md $GDF --spec-type draft-dflash2 --spec-draft-n-max 7"
}
q40len() {  # q40len LEN: llama-bench and llama-server rows of the Q4_0 GGUF at one length
  local d=$1 reps=2; (( d > 16384 )) && reps=1
  [[ -z ${ONLY:-} || $ONLY == llamabench-q40 ]] && row llamabench-q40-$d python3 tools/llama_h2h.py bench --bin "$LB" \
    --gguf "$Q40" --depth $((d - 256)) --length "$d" --gen 128 --reps $reps
  GG=$Q40 llrow llama-q40 128 $d $d ""   # the same canonical ids through llama-server, as the UD-Q4_K_M rows
}
climodes() {  # climodes LEN: both engines' CLI paths, speculative and not
  cli mometal-cli-df "$MOM" $1 --ane-unaligned --dflash "$DF"
  cli mometal-cli-nospec "$MOM" $1 --ane-unaligned --no-dflash --no-pld
  cli filliptm-cli-df "$FIL" $1 --kv-bits 8 --dflash "$DF"
  cli filliptm-cli-nospec "$FIL" $1 --kv-bits 8 --no-dflash --mtp off --no-pld
}
cli() {  # cli NAME BIN LEN FLAGS...
  local name=$1 bin=$2 d=$3; shift 3
  [[ -n ${ONLY:-} && $name != "$ONLY" ]] && return 0
  EVIDENCE="$OUT/cli/$name-$d.out $OUT/cli/$name-$d.err" CLIOUT=$OUT/cli LABEL=$name-$d row "$name-$d" "$H/clibench.sh" "${name%%-*}" "$bin" "$M" "$P/prompt_$d.txt" "$d" 128 "$@"
}
STEPS_DEFAULT="smoke rec streams cli llfast mlxfast q40"
log "start [${*:-$STEPS_DEFAULT}] $HOSTKIND; mometal $($MOM --version 2>&1 | head -1); filliptm $FILC; load $(sysctl -n vm.loadavg)"
for step in ${*:-$STEPS_DEFAULT}; do
  case $step in
    rec) for d in 2048 16384 65536; do recmodes 128 $d $d; done ;;
    redo) for x in ${REDO_FAIR:-}; do ONLY=${x%%:*} recmodes 128 "${x#*:}" "${x#*:}" nospec; done ;;
    streams)
      for d in 2048 16384; do recmodes 256 $d $((d + 512)) nospec; done
      for f in "$OUT"/streams/*-g256_*.txt; do
        "$PY" -c 'import sys; from tokenizers import Tokenizer; t=Tokenizer.from_file(sys.argv[1]); t=t if hasattr(t, "encode") else t.compile(); s=open(sys.argv[2]).read(); ids=t.encode(s, add_special_tokens=False).ids; ok=t.decode(ids, skip_special_tokens=False)==s; open(sys.argv[3],"w").write("\n".join(map(str,ids))+"\n"); print(sys.argv[2].split("/")[-1], len(ids), "roundtrip ok" if ok else "ROUNDTRIP MISMATCH")' \
          "$M/tokenizer.json" "$f" "${f%.txt}.ids" | tee -a "$OUT/driver.log"
      done ;;
    exact)
      for d in 2048 16384 65536; do exactmodes 128 $d $d; done
      for d in 2048 16384 65536; do exactmodes 256 $d $((d + 512)); done
      # mlx-vlm MTP at draft block 3 too (asked 14:40): block 3 measured faster than the default 2 on the M5 Max, so the
      # tables show the faster of the two per cell as "mlx-vlm MTP fastest", with its setting
      for d in 2048 16384 65536; do mlxrow mlxvlm-mtp-b3 128 $d --draft "$MTPDRAFT" --kind mtp --mtp-file "$MTPW" --block 3; done
      for d in 2048 16384; do mlxrow mlxvlm-mtp-b3 256 $d --draft "$MTPDRAFT" --kind mtp --mtp-file "$MTPW" --block 3; done
      # eryth's exact plain stream at 64K (the COMP streams have it at 2K/16K only), same command as comp_driver.sh
      row eryth-g256-65536 ./build/eryth --model "$M" --ids "$P/ids_65536.txt" --gen 256 ${NSG:+--nsg $NSG} --ctx 66048 --kv 16 \
        --warmup 1024 --out "$OUT/streams/eryth-g256_65536.ids" --quiet --results - --tag "$TAG-eryth-g256"
      for f in "$OUT"/streams/*-exact*-g256_*.txt; do
        "$PY" -c 'import sys; from tokenizers import Tokenizer; t=Tokenizer.from_file(sys.argv[1]); t=t if hasattr(t, "encode") else t.compile(); s=open(sys.argv[2]).read(); ids=t.encode(s, add_special_tokens=False).ids; ok=t.decode(ids, skip_special_tokens=False)==s; open(sys.argv[3],"w").write("\n".join(map(str,ids))+"\n"); print(sys.argv[2].split("/")[-1], len(ids), "roundtrip ok" if ok else "ROUNDTRIP MISMATCH")' \
          "$M/tokenizer.json" "$f" "${f%.txt}.ids" | tee -a "$OUT/driver.log"
      done ;;
    cli) for d in 2048 16384 65536; do climodes $d; done ;;
    llrc)  # every llama-server cell again on the client clock; LLRC_LONG="131072 262144" adds the M4 Max's canonical plain rows
      # preflight of this llama-server build and flags: speed reported, thinking, prefix cache, context.
      # The rows send cache_prompt false on purpose (one cold request per row), so a cache result is recorded only.
      ( pc=65536; "${LOCKS[@]}" bash -c '"$0" -m "$1" -c "$2" -fa on -np 1 --jinja --host 127.0.0.1 --port 8131 --no-webui \
          -t "$3" -ngl 99 -b 2048 -ub 512 -ctk f16 -ctv f16 > "$4/preflight-llrc-server.log" 2>&1 & p=$!
        for i in $(seq 300); do curl -sf http://127.0.0.1:8131/health > /dev/null && break; sleep 1; done
        python3 "$5" --port 8131 --thinking --ctx "$2" --out "$4/preflight-llrc.json"; rc=$?
        kill $p; wait $p 2>/dev/null; exit $rc' "$LB/llama-server" "$GQ4" $pc "$LTH" "$OUT" "$H/llm_preflight.py"
        log "llrc preflight rc $?: $(cat "$OUT/preflight-llrc.json" 2>/dev/null | head -c 600)" )
      for d in 2048 16384 65536; do lrcmodes 128 $d $d; done
      for d in 2048 16384; do lrcmodes 256 $d $((d + 512)); done
      [[ -f $Q40 ]] && for d in 2048 16384 65536; do lrc llamarc-q40 128 $d $d "$Q40" ""; done
      for d in ${LLRC_LONG:-}; do lrc llamarc-plain 128 $d $d "$GQ4" ""; done ;;
    # redo single cells (M4 Max 2026-12-17: rows that started at thermal pressure above nominal), each with the same
    # function and arguments as its original step: REDO_THERM="fn:name:gen:len ..." with fn rec|cli|ll|mlx|exact|q40
    # (also the final pass over cells left with no clean attempt on any host)
    thermredo)
      for x in ${REDO_THERM:-}; do
        IFS=: read -r fn nm g d <<< "$x"; c=$d; (( g != 128 )) && c=$((d + 512))
        case $fn in
          rec) ONLY=$nm recmodes $g $d $c nospec ;;   # ONLY picks the one mode; nospec only adds the reference modes
          cli) ONLY=$nm climodes $d ;;
          ll) ONLY=${nm#all} llmodes $g $d $c ;;   # name "all": the whole paired triple (plain control + both drafts)
          mlx) ONLY=$nm mlxmodes $g $d ;;
          exact) ONLY=$nm exactmodes $g $d $c ;;
          q40) ONLY=$nm q40len $d ;;
          *) log "thermredo: unknown fn $fn in $x" ;;
        esac
      done ;;
    llfast)  # speed: plain control + draft-mtp + draft-dflash2 at each length (128 tokens); streams: same three, 256
      for d in 2048 16384 65536; do llmodes 128 $d $d; done
      for d in 2048 16384; do llmodes 256 $d $((d + 512)); done ;;
    mlxfast)
      for d in 2048 16384 65536; do mlxmodes 128 $d; done
      for d in 2048 16384; do mlxmodes 256 $d; done ;;
    smoke)  # one short row per new fast mode, to fail early; own results file (out/FAIR/smoke.jsonl), never tabulated
      ( RESULTS=$OUT/smoke.jsonl; TAG=$TAG-smoke; TRIES=1; GATE_MAX=60; OUT=$OUT/smoke; mkdir -p "$OUT/streams"
        export RESULTS TAG
        llrow llama-mtp 32 2048 2560 "-md $GMTP --spec-type draft-mtp --spec-draft-n-max 2"
        llrow llama-dflash2 32 2048 2560 "-md $GDF --spec-type draft-dflash2 --spec-draft-n-max 7"
        mlxrow mlxvlm-dflash2 32 2048 --draft "$DF" --kind dflash
        mlxrow mlxvlm-mtp 32 2048 --draft "$MTPDRAFT" --kind mtp --mtp-file "$MTPW" ) ;;
    llq4km)  # M4 Pro spot check of older llama-bench rows (taken under 25 GB swap): 2K/16K/64K, 1 try
      for d in ${LLQ_LENS:-2048 16384 65536}; do
        reps=2; (( d > 16384 )) && reps=1
        TRIES=${LLQ_TRIES:-1} row llamabench-$d python3 tools/llama_h2h.py bench --bin "$LB" --gguf "$GQ4" --depth $((d - 256)) \
          --length "$d" --gen 128 --reps $reps
      done ;;
    mlxvlm)  # mlx-vlm rows as bench_compare.sh makes them (MLX_ROWS="16384 ..."), e.g. a contended row redone
      for d in ${MLX_ROWS:-16384}; do
        row mlxvlm-$d "$PY" tools/ref.py gen --model "$M" --ids "$P/ids_$d.txt" --gen 128 --bits 4 --warmup 1024 \
          --out "$OUT/ref_$d.txt" --tag "$TAG" --results -
      done ;;
    q40)
      [[ -f $Q40 ]] || { log "q40: $Q40 missing"; continue; }
      log "q40: llama.cpp $(git -C "$LB/../.." rev-parse --short HEAD 2>/dev/null); $Q40"
      for d in 2048 16384 65536; do q40len $d; done ;;
  esac
done
log "fair done"
