#!/usr/bin/env python3
"""Measured losslessness of every drafted mode on one host: its greedy streams against its own plain greedy streams
(same engine, same target settings, same prompt), at every length and generation length both were recorded.

Exactness follows measurement, not flags (asked 2026-12-17 17:10): merge_canon.py keeps a drafted configuration on an
exact target in the speculative-exact-target class only when every compared stream is identical to its own plain;
one divergence makes it lossy ("drafted, diverges at token N"), and no compared stream makes it unverified.

Streams read (record layout of merge_canon.py, RECORD_DIR/raw/HOST/...):
  competitors and references: {COMP,COMP-X,COMP-F,FAIR}/streams/<name>[-g256]_<length>.ids (later dirs win on a clash);
    race_client text streams were tokenized back to ids by the drivers (round trip checked)
  eryth: <phase>/eryth-<variant>_<length>.txt against eryth_<length>.txt of the same phase, or of another phase with
    the same weights bits and KV bits when the variant was redone alone (phase R-*)

  stream_lossless.py HOST RECORD_DIR    prints the checks as a table; checks(rec, host) is what merge_canon.py uses
"""
import glob
import json
import os
import re
import sys

# drafted mode -> its own plain greedy (same engine, same target settings)
OWN_PLAIN = {
    "mometal-exact-df": "mometal-exact",
    "filliptm-exact-df": "filliptm-exact",
    "mometal-rec-df": "mometal-rec-nospec",
    "filliptm-rec-df": "filliptm-rec-nospec",
    "mometal-df": "mometal-default",
    "llama-mtp": "llama-plain",
    "llama-dflash2": "llama-plain",
    "mlxvlm-mtp": "mlxvlm-nodraft",
    "mlxvlm-mtp-b3": "mlxvlm-nodraft",
}


def first_div(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n, min(len(a), len(b))


def ids(path):
    try:
        return [int(x) for x in open(path).read().split()]
    except (OSError, ValueError):
        return None


def comp_streams(rec, host):
    s = {}
    for d in ("COMP", "COMP-X", "COMP-F", "FAIR"):
        for f in glob.glob(os.path.join(rec, "raw", host, d, "streams", "*_*.ids")):
            base = os.path.basename(f)[:-4]
            if ".t" in base:          # per-try evidence copies (name_L.ids.t2) never end in .ids, but be safe
                continue
            name, L = base.rsplit("_", 1)
            gen = 128
            if name.endswith("-g256"):
                name, gen = name[:-5], 256
            v = ids(f)
            if v and L.isdigit():
                s[(name, int(L), gen)] = (v, os.path.relpath(f, rec))
    return s


def phase_bits(rec, host, phase):
    try:
        for line in open(os.path.join(rec, "raw", host, phase, "results.jsonl")):
            r = json.loads(line)
            if r.get("kind") == "eryth":
                return r.get("bits"), r.get("kv_bits")
    except (OSError, ValueError):
        pass
    return None, None


def checks(rec, host):
    """{key: [check, ...]}: key = competitor mode name, or ("eryth-<variant>", bits, kv_bits)."""
    out = {}
    s = comp_streams(rec, host)
    for (name, L, gen), (v, f) in sorted(s.items()):
        ref = OWN_PLAIN.get(name)
        if ref and (ref, L, gen) in s:
            rv, rf = s[(ref, L, gen)]
            n, m = first_div(v, rv)
            out.setdefault(name, []).append({"length": L, "gen": gen, "reference": ref, "first_divergence": n,
                                             "compared": m, "identical": n == m, "files": [f, rf]})
    plains = {}   # (bits, kv, L) -> (ids, file), first phase wins
    phases = sorted(d for d in os.listdir(os.path.join(rec, "raw", host))
                    if os.path.isfile(os.path.join(rec, "raw", host, d, "results.jsonl")))
    pb = {p: phase_bits(rec, host, p) for p in phases}
    for p in phases:
        for f in glob.glob(os.path.join(rec, "raw", host, p, "eryth_*.txt")):
            L = os.path.basename(f)[6:-4]
            if L.isdigit():
                plains.setdefault((pb[p], int(L)), (ids(f), os.path.relpath(f, rec)))
    for p in phases:
        for f in glob.glob(os.path.join(rec, "raw", host, p, "eryth-*_*.txt")):
            name, L = os.path.basename(f)[:-4].rsplit("_", 1)
            if not L.isdigit():
                continue
            v = ids(f)
            same = os.path.join(rec, "raw", host, p, f"eryth_{L}.txt")
            ref = (ids(same), os.path.relpath(same, rec)) if os.path.exists(same) else plains.get((pb[p], int(L)))
            if not v or not ref or not ref[0]:
                continue
            n, m = first_div(v, ref[0])
            out.setdefault((name, pb[p][0], pb[p][1]), []).append(
                {"length": int(L), "gen": 128, "reference": "eryth (plain)", "first_divergence": n, "compared": m,
                 "identical": n == m, "files": [os.path.relpath(f, rec), ref[1]], "phase": p})
    # eryth 0.2.2 phase (E022): eryth022-[w8-]default[-gG]_<L>.txt against the same cell's --exact-plain stream
    for f in glob.glob(os.path.join(rec, "raw", host, "E022*", "streams", "eryth022-*default*_*.txt")):
        name, L = os.path.basename(f)[:-4].rsplit("_", 1)
        rf = os.path.join(os.path.dirname(f), os.path.basename(f).replace("default", "plain"))
        if not L.isdigit() or not os.path.exists(rf):
            continue
        v, rv = ids(f), ids(rf)
        if not v or not rv:
            continue
        g = re.search(r"-g(\d+)$", name)
        n, m = first_div(v, rv)
        bits = 8 if "-w8-" in name else 4
        out.setdefault((re.sub(r"-g\d+$", "", name), bits, 16), []).append(
            {"length": int(L), "gen": int(g.group(1)) if g else 128, "reference": "eryth 0.2.2 --exact-plain",
             "first_divergence": n, "compared": m, "identical": n == m,
             "files": [os.path.relpath(f, rec), os.path.relpath(rf, rec)],
             "phase": os.path.basename(os.path.dirname(os.path.dirname(f)))})
    return out


def verdict(cs):
    """(class change, note) for a drafted config on an exact target, from its checks."""
    if not cs:
        return "unverified", "drafted on an exact target; no stream compared with its own plain greedy"
    bad = [c for c in cs if not c["identical"]]
    if bad:
        w = min(bad, key=lambda c: c["first_divergence"])
        return "lossy", ("drafted, diverges at token %d (of %d) from %s at %d (gen %d); %d of %d streams differ"
                         % (w["first_divergence"], w["compared"], w["reference"], w["length"], w["gen"], len(bad),
                            len(cs)))
    return "speculative-exact-target", ("streams identical to %s at %s (%d checks)" % (
        cs[0]["reference"], ", ".join(sorted({"%d/g%d" % (c["length"], c["gen"]) for c in cs})), len(cs)))


def main():
    host, rec = sys.argv[1], sys.argv[2]
    print(f"| {host} mode | reference | length | gen | first divergence | verdict for the mode |")
    print("|---|---|---|---|---|---|")
    for k, cs in sorted(checks(rec, host).items(), key=str):
        v = verdict(cs)
        name = k if isinstance(k, str) else f"{k[0]} ({k[1]}-bit, kv{k[2]})"
        for c in sorted(cs, key=lambda c: (c["length"], c["gen"])):
            fd = "identical" if c["identical"] else str(c["first_divergence"])
            print(f"| {name} | {c['reference']} | {c['length']:,} | {c['gen']} | {fd} (of {c['compared']}) | {v[0]} |")


if __name__ == "__main__":
    main()
