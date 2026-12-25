#!/usr/bin/env python3
"""Markdown speed table from tools/glimmer_bench.sh rows: glimmer_table.py ROWS.jsonl [ROWS.jsonl ...]

Per prompt length and engine: the median over rounds, with the min-max range, of prefill tok/s, time to first token
(the prefill wall time) and decode tok/s; how many rounds there were; how many rowguard marked contended; the
hottest GPU temperature any of its rows reached; with rows that carry energy (tools/glimmer_bench.sh), decode tokens
per joule. Contended rows are left out of the medians and counted.
"""
import json
import os
import statistics
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rowguard import is_contended as contended  # noqa: E402


def cell(v, fmt):
    if not v:
        return "-"
    return f"{fmt.format(statistics.median(v))} ({fmt.format(min(v))}-{fmt.format(max(v))})"


def main():
    rows = [json.loads(l) for f in sys.argv[1:] for l in open(f) if l.strip()]
    host = rows[0]["host"] if rows else {}
    print(f"{host.get('machine')} ({host.get('chip')}, {host.get('gpu_cores')}-core GPU, {host.get('memory_gb')} GB, "
          f"macOS {host.get('macos')} {host.get('macos_build')}), eryth {host.get('eryth_commit')}\n")
    en = any((r.get("energy") or {}).get("tokens_per_j") for r in rows)
    print("| prompt (tokens) | engine | prefill tok/s | time to first token, s | decode tok/s |"
          + (" decode tokens per joule |" if en else "") + " rounds (contended) | GPU max C |")
    print("|---|---|---|---|---|" + ("---|" if en else "") + "---|---|")
    for L in sorted({r["length"] for r in rows}):
        for e in ("eryth", "llama"):
            rs = [r for r in rows if r["length"] == L and r["engine"] == e]
            if not rs:
                continue
            ok = [r for r in rs if not contended(r["rowguard"])]
            temps = [r["rowguard"].get("thermal_max_during", {}).get("gpu_temp_c") for r in rs]
            temps = [t for t in temps if t is not None]
            name = "eryth" if e == "eryth" else f"llama.cpp {rs[0].get('llama_commit', '')}"
            print(f"| {L // 1024}K ({rs[0]['prompt']:,}) | {name} | {cell([r['prefill_tps'] for r in ok], '{:.1f}')} | "
                  f"{cell([r['prefill_s'] for r in ok], '{:.1f}')} | {cell([r['decode_tps'] for r in ok], '{:.1f}')} | "
                  + (f"{cell([r['energy']['tokens_per_j'] for r in ok if (r.get('energy') or {}).get('tokens_per_j')], '{:.2f}')} | "
                     if en else "") +
                  f"{len(rs)} ({len(rs) - len(ok)}) | {max(temps) if temps else '-'} |")


if __name__ == "__main__":
    main()
