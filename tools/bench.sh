#!/bin/bash
# Run one benchmark command while sampling the machine (scripts/machine_state.py), then append the command's
# JSON result row (its last stdout line, printed with --results -) to results.jsonl with the machine state merged in.
# usage: tools/bench.sh LABEL CMD...    (run from the engine dir; tools/machine_state.py)
# Env: IGNORE (extra regex of our own processes for the state summary, e.g. 'llama-bench|llama-server');
#      ROWS=all appends every JSON row the command prints (e.g. one per llama-bench test), not only the last;
#      RESULTS (file the rows go to, default results.jsonl in the repo root);
#      FOREIGN (regex of processes that mark a row contended when running at the start, default 'pytest').
set -euo pipefail
LABEL=$1; shift
cd "$(dirname "$0")/.."
MS=tools/machine_state.py
D=.scratch/state/$(date +%Y%m%d-%H%M%S)-$LABEL
mkdir -p "$D"
RESULTS=${RESULTS:-results.jsonl}
FOREIGN_START=$(pgrep -fl "${FOREIGN:-pytest}" | grep -v -e eryth -e machine_state || true)
"$@" > "$D/out.txt" 2> "$D/err.txt" &
PID=$!
python3 "$MS" sample "$D/state.jsonl" --interval 5 --until-pid $PID --label "$LABEL" &
SPID=$!
wait $PID || { echo "command failed, see $D/err.txt" >&2; kill $SPID 2>/dev/null; exit 1; }
wait $SPID || true
python3 "$MS" summary "$D/state.jsonl" --ignore 'eryth|ref\.py|machine_state|bench\.sh|check\.sh|ref_speed\.sh|serve_test|kv_compare'"${IGNORE:+|$IGNORE}" > "$D/state_summary.json"
python3 - "$D" "$FOREIGN_START" "${ROWS:-last}" "$RESULTS" <<'PY'
import json, sys
d, foreign, which, results = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
rows = [l for l in open(d + "/out.txt") if l.startswith("{")]
st = json.load(open(d + "/state_summary.json"))
for line in rows if which == "all" else rows[-1:]:
    row = json.loads(line)
    row["machine_state"] = st
    row["foreign_at_start"] = foreign
    row["contended"] = bool(foreign) or bool(st.get("foreign_procs_cpu_ge20"))
    row["state_dir"] = d
    open(results, "a").write(json.dumps(row) + "\n")
    print(json.dumps(row))
PY
