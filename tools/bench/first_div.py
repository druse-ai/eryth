#!/usr/bin/env python3
"""First divergence of 256-token greedy streams, per host: each fast or lossy mode against its own engine's exact or
plain greedy stream, and every stream against eryth's exact plain stream (kv16) and mlx-vlm's.

  first_div.py [--json OUT.json] STREAMS_DIR...   (files <name>-g256_<length>.ids; later dirs win on a name clash)

Per pair: the first position where the two streams differ (256 = identical over the whole stream) and token agreement
(fraction of positions with the same id, over the shorter stream). Agreement after a divergence mostly counts tokens
that happen to line up again, so read first divergence as the lossless check and agreement as the size of the drift.
Note: race_client streams are text, tokenized back to ids with the target tokenizer (the drivers check the round trip).
"""
import glob
import json
import os
import sys

# (mode, reference, why)
PAIRS = [
    ("mometal-exact-df", "mometal-exact", "DFlash on the exact target vs exact greedy (lossless claim)"),
    ("mometal-rec-nospec", "mometal-exact", "recommended plain (KV8, FastLmHead auto, ANE) vs exact"),
    ("mometal-rec-df", "mometal-rec-nospec", "recommended DFlash vs its own plain (same lossy settings)"),
    ("mometal-rec-df", "mometal-exact", "recommended DFlash vs exact"),
    ("mometal-df", "mometal-default", "first-run DFlash vs first-run default"),
    ("mometal-default", "mometal-exact", "first-run default vs first-run exact"),
    ("filliptm-exact-df", "filliptm-exact", "DFlash on the exact target vs exact greedy (lossless claim)"),
    ("filliptm-rec-nospec", "filliptm-exact", "recommended plain without PLD (KV8, ANE default) vs exact"),
    ("filliptm-rec-plain", "filliptm-exact", "recommended plain (KV8, PLD on) vs exact"),
    ("filliptm-rec-df", "filliptm-rec-nospec", "recommended DFlash vs its own plain"),
    ("filliptm-rec-df", "filliptm-exact", "recommended DFlash vs exact"),
    ("filliptm-df", "filliptm-plain", "first-run DFlash (KV8) vs first-run plain (KV16)"),
    ("llama-mtp", "llama-plain", "llama.cpp draft-mtp vs llama-server plain"),
    ("llama-dflash2", "llama-plain", "llama.cpp draft-dflash2 vs llama-server plain"),
    ("mlxvlm-mtp", "mlxvlm-nodraft", "mlx-vlm MTP (default block 2) vs mlx-vlm no draft"),
    ("mlxvlm-mtp-b3", "mlxvlm-nodraft", "mlx-vlm MTP block 3 vs mlx-vlm no draft"),
]
ANCHORS = ("eryth", "mlxvlm")


def load(dirs):
    s = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "*-g256_*.ids")):
            name, L = os.path.basename(f)[:-4].rsplit("-g256_", 1)
            s[(name, int(L))] = [int(x) for x in open(f).read().split()]
    return s


def cmp(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    m = min(len(a), len(b))
    return n, (sum(x == y for x, y in zip(a, b)) / m if m else None), m


def main():
    args = sys.argv[1:]
    jout = None
    if args[:1] == ["--json"]:
        jout, args = args[1], args[2:]
    s = load(args)
    rows = []
    for L in sorted({L for _, L in s}):
        for mode, ref, why in PAIRS:
            if (mode, L) in s and (ref, L) in s:
                n, agr, m = cmp(s[(mode, L)], s[(ref, L)])
                rows.append({"length": L, "mode": mode, "reference": ref, "first_divergence": n, "compared": m,
                             "agreement": agr and round(agr, 4), "why": why})
        for name in sorted(k for k, l in s if l == L):
            for anc in ANCHORS:
                if anc != name and (anc, L) in s:
                    n, agr, m = cmp(s[(name, L)], s[(anc, L)])
                    rows.append({"length": L, "mode": name, "reference": anc, "first_divergence": n, "compared": m,
                                 "agreement": agr and round(agr, 4), "why": f"vs {anc} plain greedy"})
    print("| prompt | mode | reference | first divergence | agreement | note |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        fd = "identical" if r["first_divergence"] == r["compared"] else str(r["first_divergence"])
        print(f"| {r['length']:,} | {r['mode']} | {r['reference']} | {fd} (of {r['compared']}) | "
              f"{r['agreement']:.1%} | {r['why']} |")
    if jout:
        json.dump(rows, open(jout, "w"), indent=1)


if __name__ == "__main__":
    main()
