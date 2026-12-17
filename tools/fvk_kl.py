#!/usr/bin/env python3
"""Teacher-forced full-vocabulary KL between two logits files in the FVK1 format (uint32 0x314B5646, uint32 vocab,
then float32 rows): a reference (for example mlx-vlm with bf16 activations) and an engine's rows at the same positions
(eryth --tf IDS --tf-out FILE). Per position KL(ref || engine) over the whole vocabulary; top-1 = the engine's argmax
equals the reference argmax. Prints one JSON row (extra fields from --label/--meta are copied in).

  fvk_kl.py REF.fvk ENGINE.fvk [--label NAME] [--meta '{"k": "v"}']
Needs numpy.
"""
import argparse, json, struct

import numpy as np


def load(p):
    with open(p, "rb") as f:
        magic, V = struct.unpack("<II", f.read(8))
        assert magic == 0x314B5646, f"{p}: not an FVK1 file"
        return np.frombuffer(f.read(), dtype="<f4").reshape(-1, V)


def logsm(x):
    m = x.max()
    return x - (m + np.log(np.exp(x - m).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref"); ap.add_argument("eng")
    ap.add_argument("--label", default=""); ap.add_argument("--meta", default="{}")
    a = ap.parse_args()
    R, E = load(a.ref), load(a.eng)
    n = min(len(R), len(E))
    kls, top1, gaps = [], 0, []
    for i in range(n):
        lp, lq = logsm(R[i].astype(np.float64)), logsm(E[i].astype(np.float64))
        kls.append(float(np.sum(np.exp(lp) * (lp - lq))))
        rb, eb = int(np.argmax(R[i])), int(np.argmax(E[i]))
        top1 += rb == eb
        if rb != eb:
            gaps.append([i, round(float(lp[rb] - lp[eb]), 4)])  # reference log-prob gap of the engine's choice
    k = np.array(kls)
    row = {"kind": "fvk-kl", "label": a.label, "ref": a.ref, "engine": a.eng, "rows_ref": len(R), "rows_engine": len(E),
           "scored": n, "mean_kl": float(k.mean()), "median_kl": float(np.median(k)), "p95_kl": float(np.percentile(k, 95)),
           "max_kl": float(k.max()), "top1_agree": top1, "top1_agree_pct": round(100.0 * top1 / n, 2),
           "top1_disagree": gaps}
    row.update(json.loads(a.meta))
    print(json.dumps(row))


if __name__ == "__main__":
    main()
