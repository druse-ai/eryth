#!/usr/bin/env python3
"""Thermal state at the start of every row of one host, from the row's own state.jsonl (machine_state.py samples).

usage: thermal_rescan.py HOST RECORD_DIR [--json OUT]      (record layout: merge_canon.py)
For each row in RECORD_DIR/raw/HOST/*/results.jsonl it reads RECORD_DIR/state/HOST/<run id>/state.jsonl: thermal pressure and the hottest
GPU/CPU sensor in the first sample (row start), and the worst pressure and GPU max over the row. A row is "thermal" when
its start pressure is above nominal (treated like contended: retried). It also groups rows into cells (kind/label and
prompt length) and says whether eryth and the competitors at one length started in similar thermal states.
Added 2026-12-17 after the M4 Max MacBook Pro ran back-to-back rows at GPU 74-104 C with pressure moderate/heavy."""
import json, glob, os, sys, collections

LEVELS = ["nominal", "moderate", "heavy", "trapping", "sleeping"]
REC = None   # the record directory; merge_canon.py sets it, main() takes it from the command line


def start_state(sd):
    p = os.path.join(REC, "state", sd[0], sd[1], "state.jsonl")
    try:
        ss = [json.loads(l) for l in open(p)]
    except (OSError, ValueError):
        return None
    ss = [s for s in ss if s.get("kind") == "sample"]
    if not ss:
        return None
    s0 = ss[0]
    tp = [s.get("thermal_pressure") for s in ss if s.get("thermal_pressure") in LEVELS]
    g = [s["gpu_temp_c"] for s in ss if s.get("gpu_temp_c")]
    return {"start_pressure": s0.get("thermal_pressure"), "start_gpu_c": s0.get("gpu_temp_c"),
            "start_cpu_c": s0.get("cpu_temp_c"),
            "max_pressure": max(tp, key=LEVELS.index) if tp else None, "max_gpu_c": max(g) if g else None,
            "not_nominal_frac": round(sum(x != "nominal" for x in tp) / len(tp), 2) if tp else None}


def main():
    global REC
    host, REC = sys.argv[1], sys.argv[2]
    out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    res = []
    for f in sorted(glob.glob(os.path.join(REC, "raw", host, "*", "results.jsonl"))):
        phase = f.split(os.sep)[-2]
        for l in open(f):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            sd = (r.get("state_dir") or "").rstrip("/").split("/")[-1]
            st = start_state((host, sd)) or {}
            res.append(dict(st, phase=phase, run_id=sd, kind=r.get("kind"), label=r.get("label") or r.get("variant"),
                            prompt=r.get("prompt") or r.get("prompt_length"), decode_tps=r.get("decode_tps"),
                            thermal=st.get("start_pressure") not in (None, "nominal")))
    if out:
        json.dump(res, open(out, "w"), indent=1)
    n = len(res); th = [x for x in res if x["thermal"]]
    print(f"{host}: {n} rows, {len(th)} started above nominal pressure")
    byph = collections.Counter((x["phase"], x["start_pressure"]) for x in res)
    for k in sorted(byph, key=str):
        print("  ", k, byph[k])
    for x in th:
        print(f"  thermal start: {x['phase']:5} {x['run_id']:48} {x['start_pressure']:9} gpu {x['start_gpu_c']} "
              f"cpu {x['start_cpu_c']}  max {x['max_pressure']} gpu max {x['max_gpu_c']}")


if __name__ == "__main__":
    main()
