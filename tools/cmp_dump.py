#!/usr/bin/env python3
"""Compare two QW_DUMP2 files (H of the last prompt token after every half layer, bf16 [80][8192]).
usage: cmp_dump.py A.bin B.bin"""
import struct
import sys


def load(p):
    d = open(p, "rb").read()
    u = struct.unpack(f"{len(d) // 2}H", d)
    return [struct.unpack("f", struct.pack("I", x << 16))[0] for x in u]


a, b = load(sys.argv[1]), load(sys.argv[2])
W = 8192
for i in range(len(a) // W):
    x, y = a[i * W:(i + 1) * W], b[i * W:(i + 1) * W]
    num = sum((p - q) ** 2 for p, q in zip(x, y)) ** 0.5
    den = sum(p * p for p in x) ** 0.5 or 1.0
    mx = max(abs(p - q) for p, q in zip(x, y))
    print(f"layer {i // 2:2d} {'attn' if i % 2 == 0 else 'moe '}: rel L2 {num / den:.3e}  max abs {mx:.3e}  |a| {den:.1f}")
