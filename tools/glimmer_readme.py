#!/usr/bin/env python3
"""The README's Muse Glimmer table, from the committed rows (called by tools/canon_publish.py).

Machine: the M5 Max if docs/bench/glimmer-speed-m5max.jsonl exists, else the M4 Max. Per prompt length, tok/s:
eryth and llama.cpp prefill and plain decode (tools/glimmer_bench.sh rows; rows rowguard marked contended left
out), eryth's drafted decode (the default, and bit-identical: --fast-verify 0), and llama.cpp's drafted decode at
its fastest mode per length (DFlash 2 alone or with n-gram drafts, --spec-draft-n-max 7 or 15) (tools/glimmer_dflash_bench.sh rows, docs/bench/glimmer-dflash-<machine>.jsonl). Each
cell is the median over its rows. A note says how drafted output compares with eryth's plain output in those rows.
"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rowguard import is_contended  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = {"m5max": "M5 Max", "m4max": "M4 Max"}
COMPUTER = {"Mac17,14": "Mac Studio", "Mac16,6": "MacBook Pro", "Mac16,7": "MacBook Pro"}


def rows(path):
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def contended(r):
    return is_contended(r.get("rowguard"))


def med(v, fmt):
    return fmt.format(statistics.median(v)) if v else "-"


def block():
    slug = next((s for s in ("m5max", "m4max") if os.path.exists(os.path.join(ROOT, f"docs/bench/glimmer-speed-{s}.jsonl"))), None)
    if slug is None:
        return "Muse Glimmer results are being measured."
    sp = [r for r in rows(os.path.join(ROOT, f"docs/bench/glimmer-speed-{slug}.jsonl")) if not contended(r)]
    df = [r for r in rows(os.path.join(ROOT, f"docs/bench/glimmer-dflash-{slug}.jsonl")) if not contended(r["row"])]
    lens = sorted({r["length"] for r in sp})
    head = "| tok/s | " + " | ".join(f"{L // 1024}K" for L in lens) + " |"
    out = [head, "|---|" + "---|" * len(lens)]

    def speed(engine, key, fmt):
        return [med([r[key] for r in sp if r["engine"] == engine and r["length"] == L], fmt) for L in lens]

    def drafted(mode):
        return [med([r["row"]["decode_tps"] for r in df if r["mode"] == mode and r["prompt_ids"] == f"ids_{L}"], "{:.1f}")
                for L in lens]
    def llama_drafted():  # per length the llama.cpp drafting mode with the highest median
        v = []
        for L in lens:
            ms = {r["mode"] for r in df if r["mode"].startswith("llama") and r["prompt_ids"] == f"ids_{L}"}
            best = max((statistics.median([r["row"]["decode_tps"] for r in df if r["mode"] == m
                                          and r["prompt_ids"] == f"ids_{L}"]) for m in ms), default=None)
            v.append("-" if best is None else f"{best:.1f}")
        return v
    lines = [("eryth prefill", speed("eryth", "prefill_tps", "{:.0f}")),
             ("llama.cpp Q4_K prefill", speed("llama", "prefill_tps", "{:.0f}")),
             ("eryth decode, plain", speed("eryth", "decode_tps", "{:.1f}")),
             ("llama.cpp decode", speed("llama", "decode_tps", "{:.1f}")),
             ("llama.cpp decode, drafted (fastest mode)", llama_drafted()),
             ("eryth decode, drafted (default)", drafted("default")),
             ("eryth decode, drafted, bit-identical (`--fast-verify 0`)", drafted("pld"))]
    for lab, v in lines:
        if any(x != "-" for x in v):
            out.append(f"| {lab} | " + " | ".join(v) + " |")
    h = sp[0]["host"] if sp else {}
    comp = COMPUTER.get(h.get("machine"), h.get("machine"))
    match = [r.get("tokens_matched_vs_eryth") == r.get("gen") for r in sp if r["engine"] == "llama"]
    same = {m: [r["identical_to_plain"] for r in df if r["mode"] == m] for m in ("default", "pld")}
    note = (f"Muse Glimmer 1.5 30B (Meta's INT4), {NAMES[slug]} {comp} ({h.get('gpu_cores')}-core GPU, "
            f"{h.get('memory_gb')} GB), greedy, the same prompt ids for both engines, median of 3 rotated rounds "
            "(contended ones left out). Drafted rows: 256 tokens; llama.cpp's fastest of DFlash 2 alone or with "
            "n-gram drafts. The 2K continuation repeats its prompt's text.")
    tail = []
    if match:
        tail.append(f"llama.cpp's tokens equal eryth's in {sum(match)} of {len(match)} runs")
    for m, lab in (("pld", "`--fast-verify 0` output"), ("default", "the default's")):
        if same[m]:
            tail.append(f"{lab} equals eryth's plain in {sum(same[m])} of {len(same[m])}")
    return "\n".join([note, ""] + out + ["", "; ".join(tail) + (". " if tail else "")
                                         + "The default verifies with tensor ops (M5) and is checked against the "
                                         "reference ([drafting](docs/muse-glimmer-dflash.md))."])


def drafted_speedup():
    """(lowest, highest, chip) over prompt lengths of median default drafted decode / median plain decode, or None;
    chip is "M5" or "M4", the machine of the rows."""
    slug = next((s for s in ("m5max", "m4max") if os.path.exists(os.path.join(ROOT, f"docs/bench/glimmer-dflash-{s}.jsonl"))), None)
    if slug is None:
        return None
    df = [r for r in rows(os.path.join(ROOT, f"docs/bench/glimmer-dflash-{slug}.jsonl")) if not contended(r["row"])]
    g = []
    for n in sorted({r["prompt_ids"] for r in df}):
        p = [r["row"]["decode_tps"] for r in df if r["prompt_ids"] == n and r["mode"] == "plain"]
        d = [r["row"]["decode_tps"] for r in df if r["prompt_ids"] == n and r["mode"] == "default"]
        if p and d:
            g.append(statistics.median(d) / statistics.median(p))
    return (min(g), max(g), NAMES[slug].split()[0]) if g else None


if __name__ == "__main__":
    print(block())
