#!/usr/bin/env python3
"""Annotate the last row of a results JSONL (the row tools/bench.sh just appended) and print it.

  rowannotate.py RESULTS "<vmsnap before>" "<vmsnap after>" [ROWGUARD_INFO_JSON]

Adds swap_mb_start/end, mem_pressure_level_start and d_<counter> vm_stat deltas (swapins, swapouts, pageins, pageouts,
compressions, decompressions) measured around the whole bench.sh call. Given rowguard.py's info file, adds the
rowguard record, thermal_start, thermal_max_during, contended_thermal and the contention verdict:
contended = contended_pid_rule (a process outside the row's tree used more than 5 % of a core on average, or more
than 3 CPU s in a row under 60 s, or did GPU work, or moved more disk bytes than rowguard allows, or one of
rowguard's probes failed during the row: contended_probe) OR contended_thermal (thermal pressure not nominal at the
start) OR contended_job_record (rowguard v8: the job queue record's window over the row, when the row ran as a
queue job). The row also gets queue_mode (how it waited for the GPU: <queue> --bench, lockf, none).
bench.sh's own name-based flag (a process at >= 20 % ps %CPU in the state samples) is kept as contended_name_rule,
a record only: ps %CPU is a short-window estimate and flagged rows for daemons that used well under 1 % of a core.
Info files of rowguard versions before the CPU-seconds rule keep the old verdict (name rule OR pid rule).
"""
import json
import os
import sys

p, a, b = sys.argv[1:4]
gi = sys.argv[4] if len(sys.argv) > 4 else ""
kv = lambda s: dict(x.split("=", 1) for x in s.split())
A, B = kv(a), kv(b)
lines = open(p).read().splitlines()
r = json.loads(lines[-1])
r["swap_mb_start"], r["swap_mb_end"] = float(A["swap"]), float(B["swap"])
r["mem_pressure_level_start"] = int(A["pressure"])
for k in ("Swapins", "Swapouts", "Pageins", "Pageouts", "Compressions", "Decompressions"):
    r["d_" + k.lower()] = int(B[k]) - int(A[k])
if gi and os.path.exists(gi):
    g = json.load(open(gi))
    r["rowguard"] = g
    r["contended_name_rule"] = bool(r.get("contended"))
    if "contended" in g:   # v8: rowguard's own verdict OR the job queue record's window
        r["contended"] = bool(g["contended"])
    elif "foreign CPU by CPU seconds" in str(g.get("rule")):
        # rowguard v5 judges every foreign process by its measured CPU seconds over the row; the sampler's name-based
        # >= 20 % ps peak (machine_state foreign_procs_cpu_ge20) stays in contended_name_rule as a record only
        r["contended"] = bool(g.get("contended_pid_rule")) or bool(g.get("contended_thermal"))
    else:
        r["contended"] = bool(r.get("contended")) or bool(g.get("contended_pid_rule")) or bool(g.get("contended_thermal"))
    r["thermal_start"] = g.get("thermal_start")
    r["thermal_max_during"] = g.get("thermal_max_during")
    r["contended_thermal"] = bool(g.get("contended_thermal"))
    r["contended_job_record"] = bool(g.get("contended_job_record"))
    r["queue_mode"] = g.get("queue_mode")
lines[-1] = json.dumps(r)
open(p, "w").write("\n".join(lines) + "\n")
print(lines[-1])
