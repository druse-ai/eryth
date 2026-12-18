#!/bin/bash
# eryth 0.2.1 canonical rerun on one machine (2026-12-17). Every row runs through tools/bench_compare.sh (TAG, WHAT
# erythv with ERYTH_VARIANTS, WHAT mometal with MOMBENCH) -> tools/rowguard.py -> tools/bench.sh, which samples the
# machine for every row and redoes contended rows; this script sequences the phases per machine, holds the GPU lock
# per phase, runs the preflight first and samples the whole run (tools/machine_state.py).
# The 2026-12-17 rows ran eryth v0.2.1, which drafts only when asked: an erythv variant on a later release that should
# decode plainly needs --exact-plain in its arguments. The eryth rows in the published tables are from e022_driver.sh.
#
# usage: HOSTKIND=m4max|m4pro|m5max W=<work dir> MODEL4=<snapshot> [MODEL8=<snapshot>] tools/bench/canon_driver.sh
#          [phase...]   (phases per machine: the case blocks below; default: all of that machine's phases in order;
#          settings: env.inc)
set -uo pipefail
source "$(dirname "$0")/env.inc"
cd "$R"
export PROMPTS=$P OUT_BASE=$W/out PY NSG
export TAG=${TAG:-canon-0.2.1-$HOSTKIND-2026-12-17}
export LOADMAX=${LOADMAX:-2.5}   # idle load1 was 1.0-1.9 on these machines (sshd, terminal, node_exporter)
mkdir -p "$OUT_BASE"
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT_BASE/canon.log"; }

case $HOSTKIND in
  m4max)
    export MLX=$M
    export GGUF=${GGUF:-$G/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf} LLAMA_BIN=$LB
    export MOMBENCH=$H/mombench.sh MOMETAL=$MOM MOMOUT=$OUT_BASE/mometal
    VARS="mtp1 --mtp 1 --mtp-weights $MTPW
dflash --dflash $DF"
    PRE_CTX=262144; ALL="pre A B C D" ;;
  m5max)
    M4=$M
    export MLX=${M8:?set MODEL8 to the mlx-community 8-bit snapshot directory}
    export DAEMONS=${DAEMONS-}                    # GUI login: mediaanalysisd etc. always run at ~0% (run with DAEMONS= in env)
    MTP8=$MTPW8; MTP4=$MTPW
    PRE_CTX=1048576; ALL="pre A B C D E F" ;;
  m4pro)
    export MLX=$M
    export DAEMONS=                               # mediaanalysisd/cloudphotod always ran here at ~0% CPU
    PRE_CTX=262144; ALL="pre A B C M" ;;
esac
phases=${*:-$ALL}

# whole-run machine state, separate from bench.sh's per-row sampling
python3 tools/machine_state.py sample "$OUT_BASE/whole_run_state.jsonl" --interval 5 --until-pid $$ --label canon-whole &
log "start [$phases] $HOSTKIND"
log "load $(sysctl -n vm.loadavg); $(sysctl vm.swapusage); locks: ${LOCKS[*]}"
log "eryth $(git rev-parse --short HEAD) src sha1 engine $(cat src/*.h src/*.mm src/*.inc | shasum | cut -c1-12) kernels $(cat src/kernels.metal src/kernels_sg.metal | shasum | cut -c1-12) binary $(shasum build/eryth | cut -c1-12)"

srv_wait() {  # srv_wait PID URL MODEL: until a 1-token chat reply comes back
  local pid=$1 url=$2 model=$3
  until curl -sf "$url/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" >/dev/null 2>&1; do
    kill -0 "$pid" 2>/dev/null || return 1
    sleep 2
  done
}

preflight() {
  local d=$OUT_BASE/preflight p; mkdir -p "$d"
  if [[ -n ${GGUF:-} ]]; then
    # llama-server with the benchmark's settings (tools/llama_h2h.py COMMON, -t = performance cores), --jinja for chat
    "$LLAMA_BIN/llama-server" -m "$GGUF" -c $PRE_CTX -fa on -np 1 --jinja --host 127.0.0.1 --port 8111 --no-webui \
      -t "$(sysctl -n hw.perflevel0.physicalcpu)" -ngl 99 -b 2048 -ub 512 -ctk f16 -ctv f16 > "$d/llama-server.log" 2>&1 &
    p=$!
    if srv_wait $p http://127.0.0.1:8111 x; then
      python3 "$H/llm_preflight.py" --port 8111 --thinking --ctx $PRE_CTX --out "$d/preflight_llama-server.json" >> "$d/preflight.log" 2>&1
      log "preflight llama-server rc $?: $(cat "$d/preflight_llama-server.json")"
    else log "preflight llama-server: server died"; fi
    kill $p; wait $p 2>/dev/null
    # mlx-vlm server: prefix cache on (ships off), disk tier off, thinking on (ships off). The rows use tools/ref.py
    # gen (generate_step on the ids, empty cache per run); this checks the runtime itself.
    APC_ENABLED=1 APC_DISK_ENABLED=0 "$PY" -m mlx_vlm.server --model "$MLX" --host 127.0.0.1 --port 8112 \
      --enable-thinking > "$d/mlx_vlm.server.log" 2>&1 &
    p=$!
    if srv_wait $p http://127.0.0.1:8112 "$MLX"; then
      python3 "$H/llm_preflight.py" --port 8112 --model "$MLX" --thinking --ctx $PRE_CTX --out "$d/preflight_mlx-vlm.json" >> "$d/preflight.log" 2>&1
      log "preflight mlx-vlm rc $?: $(cat "$d/preflight_mlx-vlm.json")"
    else log "preflight mlx-vlm: server died"; fi
    kill $p; wait $p 2>/dev/null
  fi
  # eryth: the release's own server (build/eryth server, which runs build/eryth serve) on this binary
  build/eryth server --model "$MLX" --ctx $PRE_CTX --kv 16 --port 8113 > "$d/eryth-server.log" 2>&1 &
  p=$!
  if srv_wait $p http://127.0.0.1:8113 x; then
    python3 "$H/llm_preflight.py" --port 8113 --thinking --ctx $PRE_CTX --out "$d/preflight_eryth.json" >> "$d/preflight.log" 2>&1
    log "preflight eryth rc $?: $(cat "$d/preflight_eryth.json")"
    curl -s http://127.0.0.1:8113/health > "$d/eryth_health.json"
  else log "preflight eryth: server died"; fi
  kill $p; wait $p 2>/dev/null
  pkill -f "eryth serve" 2>/dev/null || true
}

phase() {  # phase NAME KV DEPTHS WHAT [env...]
  local name=$1 kv=$2 depths=$3 what=$4; shift 4
  log "phase $name: kv $kv, depths [$depths], what [$what] $*"
  # the phase holds the lock, so bench_compare.sh takes none per row (GPU_LOCK empty)
  "${LOCKS[@]}" env GPU_LOCK= KV="$kv" DEPTHS="$depths" WHAT="$what" OUT="$OUT_BASE/$name" "$@" tools/bench_compare.sh \
    >> "$OUT_BASE/phase_$name.log" 2>&1
  log "phase $name exit $? ($(cat "$OUT_BASE/$name/failed.txt" 2>/dev/null | wc -l | tr -d ' ') failure lines); $(sysctl vm.swapusage)"
}

mlx2k() {  # M4 Pro: why mlx-vlm 2K prefill is half its 16K value. Warm-up length A/B, 3 runs each, through bench.sh.
  local o=$OUT_BASE/M; mkdir -p "$o"
  export RESULTS=$o/results.jsonl IGNORE='lockf|canon_driver|MTLCompilerService|node_exporter'
  for rep in 1 2 3; do
    for wu in 1024 1792 512; do
      log "mlx2k warmup $wu rep $rep"
      "${LOCKS[@]}" tools/bench.sh mlxvlm-wu$wu-2048 "$PY" tools/ref.py gen --model "$MLX" --ids "$PROMPTS/ids_2048.txt" \
        --gen 128 --bits 4 --warmup $wu --out "$o/ref_wu${wu}_2048.txt" --tag "$TAG-mlx2k-wu$wu" --results - \
        > /dev/null 2>> "$o/mlx2k.log" || log "mlx2k wu$wu rep $rep failed"
    done
  done
  for wu in 1024 2048; do  # 16K with the Method warm-up and with one of a full 2,048-token chunk
    "${LOCKS[@]}" tools/bench.sh mlxvlm-wu$wu-16384 "$PY" tools/ref.py gen --model "$MLX" --ids "$PROMPTS/ids_16384.txt" \
      --gen 128 --bits 4 --warmup $wu --out "$o/ref_wu${wu}_16384.txt" --tag "$TAG-mlx2k-wu$wu" --results - \
      > /dev/null 2>> "$o/mlx2k.log" || log "mlx2k 16K wu$wu failed"
  done
  log "mlx2k done: $(python3 -c 'import json,sys
for l in open(sys.argv[1]):
    r = json.loads(l); print(r["tag"].split("-")[-1], r["prompt"], round(r["prefill_tps"], 1), round(r["decode_tps"], 2), "C" if r["contended"] else "")' "$o/results.jsonl" | tr '\n' ';')"
}

for ph in $phases; do
  case $HOSTKIND:$ph in
    *:pre) preflight ;;
    m4max:A) phase A 16 "2048 16384 65536 131072" "mlxvlm eryth erythv llamabench llamaids mometal" ERYTH_VARIANTS="$VARS" ;;
    m4max:B) phase B 16 "262144" "mlxvlm eryth erythv llamabench llamaids mometal" ERYTH_VARIANTS="$VARS" ;;  # competitors capped at 256K
    m4max:C) phase C 8 "2048 16384 65536 131072 262144" "eryth" ;;
    m4max:D) phase D 8 "524288" "eryth" ;;   # run last (after the competitor rows)
    m5max:A) phase A 16 "2048 16384 65536 131072 262144 524288 1048576" "eryth" TRIES=2 ;;
    m5max:B) phase B 8 "2048 16384 65536 131072 262144 524288 1048576" "eryth" TRIES=2 ;;  # first plan, replaced by B1 + BL
    m5max:B1) phase B1 8 "2048 16384 65536 131072 262144" "eryth" ;;
    m5max:BL) phase BL 8 "524288 1048576" "eryth" ;;   # run last
    m5max:C) phase C 16 "2048 16384 65536 131072 262144" "eryth" MLX="$M4" ;;
    # plain vs the default draft rule (both drafters loaded, no mode given: 8-bit -> DFlash, 4-bit -> MTP 1)
    m5max:D) phase D 16 "2048 16384 65536" "eryth erythv" ERYTH_VARIANTS="rule --dflash $DF --mtp-weights $MTP8" ;;
    m5max:E) phase E 16 "2048 16384 65536" "eryth erythv" MLX="$M4" ERYTH_VARIANTS="rule --dflash $DF --mtp-weights $MTP4" ;;
    # side check: the previous M5 Max canon rows used --nsg 8; the release default is 4
    m5max:F) phase F 16 "2048 16384 65536" "eryth erythv" ERYTH_VARIANTS="nsg8 --nsg 8" ;;
    m4pro:A) phase A 16 "2048 16384 65536 131072 262144" "eryth" ;;
    m4pro:B) phase B 8 "2048 16384 65536 131072 262144 524288" "eryth" ;;  # first plan, replaced by B1 + BL
    m4pro:B1) phase B1 8 "2048 16384 65536 131072 262144" "eryth" ;;
    m4pro:BL) phase BL 8 "524288" "eryth" ;;   # run last
    m4pro:C) phase C 16 "2048 16384 65536" "eryth erythv" ERYTH_VARIANTS="mtp1 --mtp 1 --mtp-weights $MTPW" ;;
    m4pro:M) mlx2k ;;
    # mlx-vlm 2K-64K redone after an idle 23 GB voice server (another job) was quit, 2026-12-17 ~12:05
    m4pro:MV) phase MV 16 "2048 16384 65536" "mlxvlm" ;;
    # redo rows still contended: REDO="kv:length:what[:variants-name]" (not in the default list)
    *:R) for x in ${REDO:-}; do IFS=: read -r k d w <<< "$x"; phase "R-$w-$d-kv$k" "$k" "$d" "$w" ERYTH_VARIANTS="${VARS:-}"; done ;;
    *) log "unknown phase $ph for $HOSTKIND" ;;
  esac
done
log "all phases done; $(sysctl vm.swapusage)"
