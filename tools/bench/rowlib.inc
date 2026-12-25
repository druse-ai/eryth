# Shared row runner for comp_driver.sh, fair_driver.sh and e022_driver.sh. Needs log(), $R (the eryth checkout, also
# the working directory), $OUT, $RESULTS, $LOADMAX, $GATE_MAX, $TRIES, $IGNORE_GATE and gpu_queue (locks.inc).
# Each try is its own GPU job, queued as tools/gpu_queue.py decides (`QUEUE --bench --name LABEL`, or lockf -k);
# LOCKS_HELD=1 (block.sh) or a running queue job means the caller already holds the GPU for a whole block, so rows
# take no lock of their own. rowguard records the mode of every try (queue_mode).
#   gate      : load average < LOADMAX and no process >= 20 % CPU (except IGNORE_GATE) before the lock is requested
#   rowguard  : inside the lock, before the start: swap used <= 2 GB and memory pressure normal (unless ALLOW_SWAP=1)
#               and the GPU idle, waiting up to GPU_IDLE_MAX (600 s), else the try is refused; the row's own process
#               tree tracked, contention judged by process id, lock held until the whole tree has exited
#               (tools/rowguard.py)
#   vmrow     : swap / vm_stat deltas and the rowguard verdict added to the row (tools/rowannotate.py)
# Every try keeps its own rowguard file, stream text and server log (suffix .tN), so a later try never overwrites the
# evidence of an earlier one.
source "$R/tools/memgate.inc"
[[ ${LOCKS_HELD:-} == 1 ]] && LOCKS=()
gate() {
  local t0=$SECONDS l busy
  while :; do
    l=$(sysctl -n vm.loadavg | awk '{print $2}')
    busy=$(ps -Ao pcpu=,comm= | awk '$1 >= 20 {print}' | grep -Ev "$IGNORE_GATE" | head -3 | tr '\n' ' ' || true)
    if awk -v l="$l" -v m="$LOADMAX" 'BEGIN {exit !(l < m)}' && [[ -z $busy ]]; then return 0; fi
    if (( SECONDS - t0 > GATE_MAX )); then log "gate timeout: load1 $l busy [$busy]"; return 1; fi
    sleep 10
  done
}
keep_try() {  # keep_try TRY FILE...: copy this try's evidence files to FILE.tTRY (try 1 keeps the plain name too)
  local t=$1 f; shift
  for f in "$@"; do [[ -f $f ]] && cp -p "$f" "$f.t$t"; done
}
row() {  # row LABEL CMD...   (EVIDENCE="file ..." : per-try copies of the row's output files)
  local label=$1 try out v0 gi rc; shift
  mkdir -p "$OUT/rowguard"
  for (( try = 1; try <= TRIES; try++ )); do
    gate || { log "$label: not run, machine not idle"; return 0; }
    log "$label (try $try) $(sysctl vm.swapusage | sed 's/vm.swapusage: //')"
    gi=$OUT/rowguard/$label.t$try.$(date +%H%M%S).json
    v0=$(vmsnap)
    gpu_queue "$label"
    out=$("${GPU_QUEUE[@]}" python3 "$R/tools/rowguard.py" "$gi" tools/bench.sh "$label" "$@" | tail -1)
    rc=$?   # callers run with pipefail: rowguard's own status (75 = refused) survives the pipe
    # shellcheck disable=SC2086
    keep_try "$try" ${EVIDENCE:-}
    if [[ $rc == 75 && ! -f $gi ]]; then log "$label: try $try not started by the queue ($GPU_QUEUE_MODE: cancelled or timed out)"; continue; fi
    if [[ $rc == 75 ]]; then log "$label: try $try refused by rowguard: $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("refused"))' "$gi") ($gi)"; continue; fi
    [[ $out == "{"* ]] || { log "$label: FAILED rc $rc (see .scratch/state)"; return 0; }
    out=$(vmrow "$v0" "$(vmsnap)" "$gi") || { log "$label: row annotation failed"; return 0; }
    if python3 -c 'import json,sys; sys.exit(0 if json.loads(sys.argv[1]).get("contended") else 1)' "$out"; then
      log "$label contended: $(python3 -c 'import json,sys; r=json.loads(sys.argv[1]); g=r.get("rowguard",{}); print("names", r["machine_state"].get("foreign_procs_cpu_ge20"), "pid-rule cpu", g.get("foreign_cpu"), "gpu", g.get("foreign_gpu_ms"), "probe failures", g.get("probe_failures"), "job record window", ((g.get("job_record") or {}).get("window") or {}).get("contended_reasons"))' "$out")"
      continue
    fi
    log "$label ok: $(python3 -c 'import json,sys; r=json.loads(sys.argv[1]); print("prefill", r.get("prefill_tps"), "decode", r.get("decode_tps"), "gen", r.get("gen"))' "$out")"
    return 0
  done
  log "$label: still contended (or refused) after $TRIES tries"
}
