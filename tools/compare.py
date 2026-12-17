#!/usr/bin/env python3
"""Compare eryth output with the mlx-vlm reference.

  compare.py tokens A.txt B.txt [--topa a_top.txt --topb b_top.txt]   first divergence + logit margins there
  compare.py layers engine_layers.bin ref_layers.npy                   per-layer relative error of the 4x2048 stream
"""
import sys

import numpy as np


def read_ids(p):
    return [int(x) for x in open(p).read().split()]


def read_top(p):
    rows = {}
    for line in open(p):
        f = line.split()
        if int(f[0]) in rows:  # indices are token positions; a repeat means a malformed dump, not a newer row
            sys.exit(f"{p}: duplicate index {f[0]}")
        rows[int(f[0])] = [(int(k), float(v)) for k, v in (x.split(":") for x in f[1:])]
    return rows


def tokens(argv):
    a, b = read_ids(argv[0]), read_ids(argv[1])
    n = min(len(a), len(b))
    div = next((i for i in range(n) if a[i] != b[i]), None)
    same = n if div is None else div
    print(f"tokens: engine {len(a)}, reference {len(b)}, identical prefix {same}")
    if div is not None:
        print(f"first divergence at generated index {div}: engine {a[div]} vs reference {b[div]}")
        opts = dict(zip(argv[2::2], argv[3::2]))
        for name in ("--topa", "--topb"):
            if name in opts:
                t = read_top(opts[name]).get(div)
                if t:
                    print(f"  {name[2:]} top at {div}: " + ", ".join(f"{k}:{v:.4f}" for k, v in t[:3]) +
                          f"  (margin top1-top2 {t[0][1] - t[1][1]:.4f})")


def layers(argv):
    if argv[0].endswith(".npy"):
        e = np.load(argv[0]).reshape(-1, 8192)
    else:
        raw = np.fromfile(argv[0], dtype=np.uint16).astype(np.uint32) << 16
        e = raw.view(np.float32).reshape(-1, 8192)
    r = np.load(argv[1]).reshape(-1, 8192)
    n = min(len(e), len(r))
    for i in range(n):
        d = e[i] - r[i]
        rel = np.linalg.norm(d) / max(np.linalg.norm(r[i]), 1e-30)
        print(f"layer {i:2d}: rel L2 {rel:.3e}  max abs {np.abs(d).max():.3e}  |ref| max {np.abs(r[i]).max():.3e}")


if __name__ == "__main__":
    {"tokens": tokens, "layers": layers}[sys.argv[1]](sys.argv[2:])
