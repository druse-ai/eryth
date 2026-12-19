#!/bin/bash
# Run one benchmark command while sampling the machine (tools/machine_state.py), then append the command's
# JSON result row (its last stdout line, printed with --results -) to $RESULTS with the machine state merged in.
# usage: tools/bench.sh LABEL CMD...    (run from the engine dir; tools/machine_state.py)
# Env: IGNORE (extra regex of our own processes for the state summary, e.g. 'llama-bench|llama-server');
#      ROWS=all appends every JSON row the command prints (e.g. one per llama-bench test), not only the last;
#      RESULTS (file the rows go to; default .scratch/results.jsonl, not the published results.jsonl: set
#               RESULTS=results.jsonl explicitly to add rows there);
#      FOREIGN (regex of processes that mark a row contended when running at the start, default 'pytest');
#      contended here is a name-based record (FOREIGN at the start, or a process outside the ignore list at >= 20 %
#               ps %CPU in a state sample). tools/bench_compare.sh runs every row through tools/rowguard.py, whose
#               verdict by process id and measured CPU seconds and GPU time replaces it (tools/rowannotate.py keeps
#               this one as contended_name_rule). Run standalone rows the same way, queued as tools/gpu_queue.py
#               decides: QUEUE --bench --name LABEL -- python3 tools/rowguard.py INFO.json tools/bench.sh LABEL CMD...
#               when a GPU job queue is installed, else lockf -k ~/.cache/gpu.lock python3 tools/rowguard.py ...
#      ALLOW_UNPINNED=1 runs a command whose prompt file is not part of the canonical set (rows get
#               "prompt_pinned": false); without it such a command is refused before it starts.
# Prompts: every file after --ids or --chat-user in the command must be a file of the canonical prompt set
# (tools/prompts.py lookup, tools/prompt_set/manifest.json). Each row gets prompt_set, prompt_length, prompt_tokens,
# prompt_sha256 (SHA-256 of the id file) and prompt_pinned. A command with no prompt file (llama-bench, which makes
# its own synthetic tokens) gets prompt_set "none" unless the row says otherwise.
# Privacy: the row gets the machine-state summary with processes named by program only, and a row whose `machine`
# is this computer's host name gets a hardware description instead. The full sample file ($D/state.jsonl, with
# full command lines of the busiest processes) stays local under .scratch/state/.
set -euo pipefail
LABEL=$1; shift
export QW_PRESET=${QW_PRESET:-none}  # rows run the engine without presets; --preset NAME measures a preset
cd "$(dirname "$0")/.."
MS=tools/machine_state.py
# prompt files named in the command: each must be in the canonical set
PFILES=(); prev=
for x in "$@"; do
  case $prev in --ids|--chat-user) PFILES+=("$x") ;; esac
  case $x in --ids=*|--chat-user=*) PFILES+=("${x#*=}") ;; esac
  prev=$x
done
PROMPT_INFO=
if (( ${#PFILES[@]} )); then
  PROMPT_INFO=$(python3 tools/prompts.py lookup "${PFILES[@]}") || {
    if [[ ${ALLOW_UNPINNED:-0} != 1 ]]; then
      echo "bench.sh: refusing to run: a prompt file is not part of the canonical set (tools/prompts.py):" >&2
      echo "$PROMPT_INFO" >&2
      echo "build the set with tools/prompts.py build, or set ALLOW_UNPINNED=1 to record an unpinned run" >&2
      exit 2
    fi
  }
fi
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
python3 - "$D" "$FOREIGN_START" "${ROWS:-last}" "$RESULTS" "$PROMPT_INFO" <<'PY'
import json, socket, subprocess, sys
sys.path.insert(0, "tools")
import machine_state
d, foreign, which, results = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
pinfo = [json.loads(l) for l in sys.argv[5].splitlines() if l.strip()]
ids_info = [p for p in pinfo if p.get("kind") in ("ids", None)] or pinfo
if pinfo:
    p = ids_info[0]
    prompt = {"prompt_set": p.get("set") or "unpinned", "prompt_length": p.get("length"), "prompt_tokens": p.get("tokens"),
              "prompt_sha256": p.get("ids_sha256") or p["sha256"], "prompt_pinned": all(q["pinned"] for q in pinfo)}
else:
    prompt = {"prompt_set": "none", "prompt_sha256": None, "prompt_pinned": False}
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
    for k, v in prompt.items():
        row.setdefault(k, v)  # a row that already names its prompt (llama_h2h.py bench: synthetic) keeps it
    row["machine_state"] = st
    row["foreign_at_start"] = foreign
    row["contended"] = bool(foreign) or bool(st.get("foreign_procs_cpu_ge20"))
    row["state_dir"] = d
    open(results, "a").write(json.dumps(row) + "\n")
    print(json.dumps(row))
print(f"bench.sh: {len(rows if which == 'all' else rows[-1:])} row(s) appended to {results}", file=sys.stderr)
PY
