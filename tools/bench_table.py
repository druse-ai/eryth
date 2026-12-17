#!/usr/bin/env python3
"""Print a markdown speed table (decode and prefill tok/s by prompt length, one column per engine) from result rows.

  bench_table.py RESULTS.jsonl [--since TS] [--machine TEXT]

Rows are grouped by engine and prompt length: eryth, mlx-vlm and llama-server-ids rows by the depth in their ids file
name (ids_16384.txt -> 16384), llama-bench rows from tools/llama_h2h.py by their depth. When a depth was run more
than once (a contended row redone), the last uncontended row wins, else the last row. A value from a contended row
(a foreign process at >= 20% CPU during it) is marked with a dagger.
"""
import argparse
import json
import re

ENGINES = [("eryth", "eryth"), ("mlx-vlm", "mlx-vlm"), ("llama-bench", "llama.cpp (llama-bench)"),
           ("llama-server-ids", "llama.cpp (llama-server, same ids)")]


def depth_of(r):
    m = re.search(r"_(\d+)\.txt$", r.get("ids") or "")
    if m:
        return int(m.group(1))
    if r.get("kind") == "llama-bench" and r.get("depth"):
        return int(r["depth"])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--since", default="", help="only rows with ts >= this (ISO 8601, as in the rows)")
    ap.add_argument("--machine", default="", help="only rows whose machine field contains this")
    a = ap.parse_args()
    best = {}
    for line in open(a.results):
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if r.get("ts", "") < a.since or a.machine not in (r.get("machine") or ""):
            continue
        d = depth_of(r)
        if d is None or r.get("kind") not in dict(ENGINES):
            continue
        k = (r["kind"], d)
        old = best.get(k)
        if old is None or not r.get("contended") or old.get("contended"):
            best[k] = r
    depths = sorted({d for _, d in best})
    kinds = [(k, name) for k, name in ENGINES if any(kk == k for kk, _ in best)]

    def cell(k, d, field):
        r = best.get((k, d))
        if not r or r.get(field) is None:
            return ""
        v = float(r[field])
        s = f"{v:,.1f}" if v < 1000 else f"{v:,.0f}"
        return s + (" †" if r.get("contended") else "")

    head = ["prompt tokens"] + [f"decode, {n}" for _, n in kinds] + [f"prefill, {n}" for _, n in kinds]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for d in depths:
        cells = [f"{d:,}"] + [cell(k, d, "decode_tps") for k, _ in kinds] + [cell(k, d, "prefill_tps") for k, _ in kinds]
        print("| " + " | ".join(cells) + " |")
    print("\nAll values tok/s. † = contended row (a foreign process at >= 20% CPU during it).")
    exact = {k: sorted({r.get("prompt") for (kk, _), r in best.items() if kk == k and r.get("prompt")}) for k, _ in kinds}
    for k, n in kinds:
        if exact[k]:
            print(f"{n}: exact prompt lengths {', '.join(f'{p:,}' for p in exact[k])}")


if __name__ == "__main__":
    main()
