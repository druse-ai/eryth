#!/bin/bash
# Run one benchmark command while sampling the machine (tools/machine_state.py), then append the command's
# JSON result row (its last stdout line, printed with --results -) to $RESULTS with the machine state merged in.
# usage: tools/bench.sh LABEL CMD...    (run from the engine dir; tools/machine_state.py)
# Env: IGNORE (extra regex of our own processes for the state summary, e.g. 'llama-bench|llama-server');
#      ROWS=all appends every JSON row the command prints (e.g. one per llama-bench test), not only the last;
#      RESULTS (file the rows go to; default .scratch/results.jsonl, not the published results.jsonl: set
#               RESULTS=results.jsonl explicitly to add rows there);
#      FOREIGN (regex of processes that mark a row contended when running at the start, default 'pytest').
# Privacy: the row gets the machine-state summary with processes named by program only, and a row whose `machine`
# is this computer's host name gets a hardware description instead. The full sample file ($D/state.jsonl, with
# full command lines of the busiest processes) stays local under .scratch/state/.
set -euo pipefail
LABEL=$1; shift
cd "$(dirname "$0")/.."
MS=tools/machine_state.py
D=.scratch/state/$(date +%Y%m%d-%H%M%S)-$LABEL
mkdir -p "$D"
RESULTS=${RESULTS:-.scratch/results.jsonl}
# pid and program name only (no paths or arguments) of matching processes already running
FOREIGN_START=$(pgrep -fl "${FOREIGN:-pytest}" | grep -v -e eryth -e machine_state \
  | python3 -c 'import sys; sys.path.insert(0, "tools"); import machine_state as m
print(" ".join(l.split(None, 1)[0] + ":" + m.short_cmd(l.split(None, 1)[1]) for l in sys.stdin if len(l.split(None, 1)) == 2))' \
  || true)
"$@" > "$D/out.txt" 2> "$D/err.txt" &
PID=$!
python3 "$MS" sample "$D/state.jsonl" --interval 5 --until-pid $PID --label "$LABEL" &
SPID=$!
wait $PID || { echo "command failed, see $D/err.txt" >&2; kill $SPID 2>/dev/null; exit 1; }
wait $SPID || true
python3 "$MS" summary "$D/state.jsonl" --ignore 'eryth|ref\.py|machine_state|bench\.sh|check\.sh|ref_speed\.sh|serve_test|kv_compare'"${IGNORE:+|$IGNORE}" > "$D/state_summary.json"
python3 - "$D" "$FOREIGN_START" "${ROWS:-last}" "$RESULTS" <<'PY'
import json, socket, subprocess, sys
sys.path.insert(0, "tools")
import machine_state
d, foreign, which, results = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
rows = [l for l in open(d + "/out.txt") if l.startswith("{")]
st = json.load(open(d + "/state_summary.json"))
names = {socket.gethostname(), socket.gethostname().split(".")[0],
         subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True).stdout.strip()} - {""}
hw = None
for line in rows if which == "all" else rows[-1:]:
    row = json.loads(line)
    if row.get("machine") in names:  # engine and tool rows record the host name; publish the hardware instead
        hw = hw or machine_state.describe(machine_state.host_facts(""))
        row["machine"] = hw
    row["machine_state"] = st
    row["foreign_at_start"] = foreign
    row["contended"] = bool(foreign) or bool(st.get("foreign_procs_cpu_ge20"))
    row["state_dir"] = d
    open(results, "a").write(json.dumps(row) + "\n")
    print(json.dumps(row))
print(f"bench.sh: {len(rows if which == 'all' else rows[-1:])} row(s) appended to {results}", file=sys.stderr)
PY
