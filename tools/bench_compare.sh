#!/bin/bash
# One machine's speed table (docs/benchmarks.md): eryth, mlx-vlm and llama.cpp on the same machine, at several
# prompt lengths of the canonical prompt set (tools/prompts.py), every run sampled for machine state through
# tools/bench.sh. eryth, mlx-vlm and llama-server read the same id files; llama-bench makes its own synthetic tokens
# and is run at the same token counts.
#
# usage: MLX=<MLX snapshot dir> [GGUF=<first .gguf shard> LLAMA_BIN=<llama.cpp build/bin>] tools/bench_compare.sh
#
# Env (defaults in brackets):
#   MLX        mlx-community Qwen4-35B-A3B 4-bit or 8-bit snapshot directory (required)
#   GGUF       first shard of the GGUF to compare with; unset: no llama.cpp rows
#   LLAMA_BIN  directory with llama-bench and llama-server [build/bin of a llama.cpp checkout, required with GGUF]
#   PY         python with mlx-vlm installed (mlx-vlm rows; its `tokenizers` builds the prompt set) [python3]
#   PROMPTS    directory of the canonical prompt set [.scratch/prompts/eryth-prompts-v1]; built and checked against
#              tools/prompt_set/manifest.json with tools/prompts.py build before the first row
#   DEPTHS     nominal lengths of the set to run, any of 2048 16384 65536 131072 262144 524288 1048576
#              ["2048 16384 65536 131072"]; each prompt has exactly length - 256 tokens, and every engine gets a
#              context of exactly `length` tokens (eryth --ctx, llama-server -c)
#   ALLOW_UNPINNED=1  use ids_<length>.txt files in PROMPTS that are not the canonical set (no build, no check;
#              tools/bench.sh then records "prompt_pinned": false in every row). Without it, unpinned files stop the run.
#   GEN [128]  NSG (eryth --nsg) [empty: eryth's default]  KV (eryth --kv, 16 or 8) [16]
#   MB         MLX_MAX_MB_PER_BUFFER for the mlx-vlm rows [unset]
#   WHAT       which rows ["mlxvlm eryth llamabench llamaids"]; also erythv and mometal (below)
#   TAG [compare]  --tag of the eryth and mlx-vlm rows
#   ERYTH_VARIANTS  for WHAT erythv: eryth rows with extra arguments, one per line "NAME ARGS...", each a row
#              eryth-NAME-<length> (e.g. "mtp1 --mtp 1 --mtp-weights F"). No --exact-plain is added, so a variant
#              that should decode plainly says so in its ARGS.
#   MOMBENCH   for WHAT mometal: a script printing one mometal bench JSON row for args PROMPT_TOKENS MAX_SEQ
#              (tools/bench/mombench.sh; its prompt is mometal's own, not the canonical ids)
#   DAEMONS    analyser processes the gate waits for ["spotlightknowledged mediaanalysisd photoanalysisd cloudphotod"];
#              empty: none (a machine where they always run at ~0 % CPU)
#   OUT        output directory [.scratch/compare-<date>]; rows go to OUT/results.jsonl, the table to OUT/table.md.
#              Every row carries prompt_set, prompt_length, prompt_tokens and prompt_sha256 (tools/bench.sh).
#   GPU_LOCK   lock file every row holds while it runs [~/.cache/gpu.lock]; give every benchmark job on the machine
#              the same file, so two never overlap. Empty: no lock. Each row is queued by tools/gpu_queue.py: as
#              `QUEUE --bench --name LABEL` when a GPU job queue is installed, else `lockf -k GPU_LOCK` (inside a
#              running queue job: no lock, the job holds it). rowguard records the mode (queue_mode).
#   LOADMAX [1.5]  TRIES [3]  GATE_MAX [900 s]: every row is run up to TRIES times until one attempt is clean.
#              Before each attempt: wait (up to GATE_MAX) until the 1-minute load is below LOADMAX, no macOS media/
#              knowledge analyser runs, swap is <= SWAP_MAX_MB [2048] and memory pressure is normal (memgate.inc).
#              Each attempt then runs through tools/rowguard.py inside the lock: it waits for an idle GPU and a
#              nominal thermal state (refusing the attempt if they don't come), and judges contention by process id
#              and measured CPU seconds and GPU time of every other process (tools/rowguard.py, tools/rowannotate.py).
#              A refused or failed pre-check, a refusal by rowguard and a contended row all count as a try and are
#              retried; contended rows stay in the file, marked. NO_ROWGUARD=1 runs without rowguard (rows then keep
#              tools/bench.sh's name-based flag only).
#
# Exit status: 0 only when every expected row exists, has prefill_tps and decode_tps, and is uncontended. A row whose
# pre-checks or rowguard refused it TRIES times is not run (not on a busy machine), a failed command or a row without
# speed counts as missing, and a row still contended after TRIES tries counts as incomplete; each is listed in
# OUT/failed.txt and at the end, and the script exits 1.
set -euo pipefail
: "${MLX:?set MLX to the MLX snapshot directory}"
cd "$(dirname "$0")/.."
ROOT=$PWD
PY=${PY:-python3}
DEPTHS=${DEPTHS:-2048 16384 65536 131072}; GEN=${GEN:-128}; KV=${KV:-16}
WHAT=${WHAT:-mlxvlm eryth llamabench llamaids}
[ -n "${GGUF:-}" ] || WHAT=${WHAT//llamabench/}; [ -n "${GGUF:-}" ] || WHAT=${WHAT//llamaids/}
OUT=${OUT:-.scratch/compare-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
export RESULTS=$OUT/results.jsonl
export IGNORE='llama-bench|llama-server|llama_h2h|bench_compare'
LOADMAX=${LOADMAX:-1.5}; TRIES=${TRIES:-3}; GATE_MAX=${GATE_MAX:-900}
GPU_LOCK=${GPU_LOCK-$HOME/.cache/gpu.lock}
source tools/gpu_queue.inc   # gpu_queue LABEL: GPU_QUEUE=(QUEUE --bench ... or lockf -k GPU_LOCK)
GPU_QUEUE_LOCKS=(); [[ -n $GPU_LOCK ]] && GPU_QUEUE_LOCKS=("$GPU_LOCK")
BITS=$(python3 -c 'import json,sys; c=json.load(open(sys.argv[1]+"/config.json")); q=c.get("quantization") or c.get("text_config",{}).get("quantization") or {}; print(q.get("bits",4))' "$MLX")
has() { [[ " $WHAT " == *" $1 "* ]]; }
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/driver.log"; }
FAILED=()
fail() { FAILED+=("$*"); echo "$(date '+%F %T') $*" >> "$OUT/failed.txt"; log "$*"; }
source tools/memgate.inc  # memgate, vmsnap, vmrow (tools/rowannotate.py)
RG=tools/rowguard.py

DAEMONS=${DAEMONS-spotlightknowledged mediaanalysisd photoanalysisd cloudphotod}
TAG=${TAG:-compare}
gate() {
  local t0=$SECONDS l d
  while :; do
    l=$(sysctl -n vm.loadavg | awk '{print $2}')
    d=; [[ -n $DAEMONS ]] && d=$(pgrep -lx $DAEMONS | tr '\n' ' ' || true)
    if awk -v l="$l" -v m="$LOADMAX" 'BEGIN {exit !(l < m)}' && [[ -z $d ]]; then return 0; fi
    if (( SECONDS - t0 > GATE_MAX )); then log "gate timeout: load1 $l, analysers [$d]"; return 1; fi
    sleep 10
  done
}
row() {  # row LABEL CMD...: pre-checks, then bench.sh under the lock and rowguard; redo while refused or contended
  local label=$1 try out v0 gi rc ran=0; shift
  mkdir -p "$OUT/rowguard"
  for (( try = 1; try <= TRIES; try++ )); do
    gate || { log "$label (try $try): not run, machine not idle within GATE_MAX ${GATE_MAX}s"; continue; }
    memgate || { log "$label (try $try): not run, swap or memory pressure (memory gate)"; continue; }
    log "$label (try $try)"
    v0=$(vmsnap); gi=$OUT/rowguard/$label.t$try.json; rc=0
    gpu_queue "$label"
    if [[ ${NO_ROWGUARD:-0} == 1 ]]; then out=$("${GPU_QUEUE[@]}" tools/bench.sh "$label" "$@" | tail -1) || rc=$?; gi=
    else out=$("${GPU_QUEUE[@]}" python3 "$RG" "$gi" tools/bench.sh "$label" "$@" | tail -1) || rc=$?; fi
    if [[ $rc == 75 && ! -f $gi ]]; then log "$label (try $try): not started by the queue ($GPU_QUEUE_MODE)"; continue; fi
    if [[ $rc == 75 ]]; then log "$label (try $try): not run, rowguard refused it ($gi)"; continue; fi
    [[ $rc == 0 && $out == "{"* ]] || { fail "$label: command failed rc $rc (see .scratch/state)"; return 0; }
    ran=1
    out=$(vmrow "$v0" "$(vmsnap)" "$gi") || { fail "$label: row annotation failed"; return 0; }
    if ! python3 -c 'import json,sys; r=json.loads(sys.argv[1]); sys.exit(0 if r.get("prefill_tps") is not None and r.get("decode_tps") is not None else 1)' "$out" 2>/dev/null; then
      fail "$label: no row with prefill_tps and decode_tps"; return 0
    fi
    if python3 -c 'import json,sys; sys.exit(0 if json.loads(sys.argv[1]).get("contended") else 1)' "$out"; then
      log "$label contended: $(python3 -c 'import json,sys; r=json.loads(sys.argv[1]); g=r.get("rowguard") or {}
print({k: g.get(k) for k in ("foreign_cpu", "foreign_gpu_ms", "foreign_gpu_clients_new_flagged", "thermal_start",
                            "probe_failures") if g.get(k)} | ({"job_record": g["job_record"]["window"]["contended_reasons"]}
                                                               if g.get("contended_job_record") else {})
      or [r["machine_state"].get("foreign_procs_cpu_ge20"), r.get("foreign_at_start")])' "$out")"
      continue
    fi
    return 0
  done
  if (( ran )); then fail "$label: still contended after $TRIES tries (rows kept, marked contended)"
  else fail "$label: not run, refused by the pre-checks or rowguard in all $TRIES tries"; fi
}

PROMPTS=${PROMPTS:-.scratch/prompts/eryth-prompts-v1}
if [[ ${ALLOW_UNPINNED:-0} == 1 ]]; then
  export ALLOW_UNPINNED
  log "ALLOW_UNPINNED=1: prompts from $PROMPTS are used as they are; rows record whether they are pinned"
else
  "$PY" tools/prompts.py build --out "$PROMPTS"
fi
PROMPTS=$(cd "$PROMPTS" && pwd)
[ -x build/eryth ] || ./build.sh
log "eryth src sha1: engine $(cat src/*.h src/*.mm src/*.inc | shasum | cut -c1-12) kernels $(cat src/kernels.metal src/kernels_sg.metal | shasum | cut -c1-12) binary $(shasum build/eryth | cut -c1-12)"
log "model $MLX ($BITS-bit); gguf ${GGUF:-none}; depths $DEPTHS; gen $GEN; kv $KV; nsg ${NSG:-default}; what $WHAT"
"$PY" -c 'import mlx.core as mx, mlx_vlm; print("mlx", mx.__version__, "mlx-vlm", mlx_vlm.__version__)' | tee -a "$OUT/driver.log" || true
[ -z "${GGUF:-}" ] || git -C "$LLAMA_BIN/../.." rev-parse --short HEAD 2>/dev/null | sed 's/^/llama.cpp /' | tee -a "$OUT/driver.log" || true
python3 -c 'import json, sys; sys.path.insert(0, "tools"); import machine_state; print(json.dumps(machine_state.host_facts("host")))' \
  | tee "$OUT/host.json"

for d in $DEPTHS; do
  IDS=$PROMPTS/ids_$d.txt
  [[ -s $IDS ]] || { log "no $IDS: $d is not a length of the prompt set"; exit 1; }
  n=$(wc -w < "$IDS" | tr -d ' ')
  log "ids_$d.txt: $n tokens, sha256 $(shasum -a 256 "$IDS" | cut -c1-16)"
  REF=$OUT/ref_$d.txt
  if has mlxvlm; then
    row mlxvlm-$d env ${MB:+MLX_MAX_MB_PER_BUFFER=$MB} "$PY" tools/ref.py gen --model "$MLX" --ids "$IDS" \
      --gen "$GEN" --bits "$BITS" --warmup 1024 --out "$REF" --tag "$TAG" --results -
  fi
  if has eryth; then
    extra=(); [[ -s $REF ]] && extra=(--ref-tokens "$REF")
    row eryth-$d ./build/eryth --model "$MLX" --ids "$IDS" --gen "$GEN" ${NSG:+--nsg $NSG} \
      --ctx "$d" --kv "$KV" --warmup 1024 --out "$OUT/eryth_$d.txt" --quiet --results - --exact-plain \
      --tag "$TAG" ${extra[@]+"${extra[@]}"}
  fi
  if has erythv; then
    extra=(); [[ -s $REF ]] && extra=(--ref-tokens "$REF")
    while read -r vname vargs <&3; do
      [[ -n $vname ]] || continue
      # shellcheck disable=SC2086
      row eryth-$vname-$d ./build/eryth --model "$MLX" --ids "$IDS" --gen "$GEN" ${NSG:+--nsg $NSG} \
        --ctx "$d" --kv "$KV" --warmup 1024 --out "$OUT/eryth-${vname}_$d.txt" --quiet --results - \
        --tag "$TAG" $vargs ${extra[@]+"${extra[@]}"}
    done 3<<< "${ERYTH_VARIANTS:-}"
  fi
  if has llamabench; then
    reps=2; (( d > 16384 )) && reps=1
    row llamabench-$d python3 tools/llama_h2h.py bench --bin "$LLAMA_BIN" --gguf "$GGUF" --depth "$n" \
      --length "$d" --gen "$GEN" --reps $reps
  fi
  if has llamaids; then
    row llamaids-$d python3 tools/llama_h2h.py ids --bin "$LLAMA_BIN" --gguf "$GGUF" --ids "$IDS" --ctx "$d" --gen "$GEN" \
      --ref "$REF" --out "$OUT/llama_$d.txt" --log "$OUT/llama_server_$d.log"
  fi
  if has mometal; then
    row mometal-$d "${MOMBENCH:?set MOMBENCH for WHAT mometal}" "$n" "$d"
  fi
done

# tools/bench_table.py keys columns by kind and a few settings, so plain and variant eryth rows would share a column:
# with erythv rows, make tables with tools/bench/canon_table.py after tools/bench/merge_canon.py instead
if [ -s "$RESULTS" ] && ! has erythv; then python3 tools/bench_table.py "$RESULTS" | tee "$OUT/table.md"; fi
if (( ${#FAILED[@]} )); then
  log "INCOMPLETE: ${#FAILED[@]} of the expected rows are missing or contended (also in $OUT/failed.txt):"
  for f in "${FAILED[@]}"; do log "  $f"; done
  exit 1
fi
log "done: rows in $RESULTS, table in $OUT/table.md, machine description in $OUT/host.json"
