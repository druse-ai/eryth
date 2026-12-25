#!/usr/bin/env python3
"""Copy a 4-bit MLX snapshot with its router and shared-expert gates stored as 8-bit codes of the same values.

    tools/regate8.py SRC_DIR DST_DIR
    tools/regate8.py --quantize-router SRC_DIR DST_DIR

--quantize-router writes a uniform 4-bit copy whose BF16 router gates (`mlp.gate`, as mlx-community stores them) are
quantized to 4 bits (affine, groups of 64), so the quantized-router kernels can be checked the same way: run
regate8.py on that copy and compare the two. It changes the router's weights, so its output is not the source's.

mlx-lm's mixed 4-bit conversions keep `mlp.gate` and `mlp.shared_expert_gate` at 8 bits. This makes such a snapshot
from a uniform one without changing a single weight: each 4-bit code q (0..15) is written as the 8-bit code q with
the same scale and bias, so every dequantized gate weight, and so every token and logit, equals the source's. Running
eryth on SRC and DST must give identical output; that tests the 8-bit gate kernels (router_*g_*, qmm_fg) exactly.

Other files are hard-linked (or copied across file systems); config.json gets per-module 8-bit entries, as mlx-lm
writes them. Standard library only.
"""
import json
import os
import shutil
import struct
import sys
from array import array

GATES = ("mlp.gate", "mlp.shared_expert_gate")


def bf16(x):
    """round a float to bfloat16 (nearest even); returns (bits, value)"""
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u, struct.unpack("<f", struct.pack("<I", u << 16))[0]


def quant4(data, rows, k):
    """BF16 [rows, k] -> 4-bit affine codes (U32 [rows, k/8]), scales and biases (BF16 [rows, k/64])"""
    v = array("H")
    v.frombytes(data)
    f = array("f", bytes(4 * len(v)))
    tmp = array("I", (x << 16 for x in v))
    f = array("f", tmp.tobytes())
    w, sc, bi = array("I"), array("H"), array("H")
    for r in range(rows):
        for g in range(k // 64):
            grp = f[r * k + g * 64: r * k + g * 64 + 64]
            lo, hi = min(grp), max(grp)
            sb, s = bf16((hi - lo) / 15 if hi > lo else 1.0)
            bb, b = bf16(lo)
            if s == 0:
                sb, s = bf16(1.0)
            q = [min(15, max(0, int(round((x - b) / s)))) for x in grp]
            for i in range(0, 64, 8):
                w.append(sum(q[i + j] << (4 * j) for j in range(8)))
            sc.append(sb)
            bi.append(bb)
    return w.tobytes(), sc.tobytes(), bi.tobytes()


def quantize_router(src, dst):
    with open(src, "rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hl))
        base = 8 + hl
        meta = hdr.pop("__metadata__", None)
        names = sorted(hdr, key=lambda n: hdr[n]["data_offsets"][0])
        out, blobs, off, changed = {}, [], 0, []

        def put(n, t, data):
            nonlocal off
            out[n] = dict(t, data_offsets=[off, off + len(data)])
            blobs.append(data)
            off += len(data)

        for n in names:
            t = hdr[n]
            a, b = t["data_offsets"]
            f.seek(base + a)
            data = f.read(b - a)
            if n.endswith("mlp.gate.weight") and t["dtype"] == "BF16":
                rows, k = t["shape"]
                w, sc, bi = quant4(data, rows, k)
                m = n[: -len(".weight")]
                put(n, {"dtype": "U32", "shape": [rows, k // 8]}, w)
                put(m + ".scales", {"dtype": "BF16", "shape": [rows, k // 64]}, sc)
                put(m + ".biases", {"dtype": "BF16", "shape": [rows, k // 64]}, bi)
                changed.append(m)
            else:
                put(n, t, data)
    if meta is not None:
        out["__metadata__"] = meta
    h = json.dumps(out, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(dst, "wb") as g:
        g.write(struct.pack("<Q", len(h)))
        g.write(h)
        for d in blobs:
            g.write(d)
    return changed


def regate(src, dst):
    with open(src, "rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hl))
        base = 8 + hl
        meta = hdr.pop("__metadata__", None)
        names = sorted(hdr, key=lambda n: hdr[n]["data_offsets"][0])
        out, blobs, off, changed = {}, [], 0, []
        for n in names:
            t = hdr[n]
            a, b = t["data_offsets"]
            f.seek(base + a)
            data = f.read(b - a)
            mod = n[: -len(".weight")] if n.endswith(".weight") else None
            if mod and mod.endswith(GATES) and t["dtype"] == "U32":
                w = array("I")
                w.frombytes(data)
                if sys.byteorder != "little":
                    w.byteswap()
                o = array("I", bytes(8 * len(w)))
                for i, x in enumerate(w):  # 8 codes of 4 bits -> 2 words of 4 codes of 8 bits, low code first
                    o[2 * i] = (x & 15) | ((x >> 4) & 15) << 8 | ((x >> 8) & 15) << 16 | ((x >> 12) & 15) << 24
                    o[2 * i + 1] = ((x >> 16) & 15) | ((x >> 20) & 15) << 8 | ((x >> 24) & 15) << 16 | ((x >> 28) & 15) << 24
                if sys.byteorder != "little":
                    o.byteswap()
                data = o.tobytes()
                t = dict(t, shape=t["shape"][:-1] + [t["shape"][-1] * 2])
                changed.append(mod)
            out[n] = dict(t, data_offsets=[off, off + len(data)])
            blobs.append(data)
            off += len(data)
    if meta is not None:
        out["__metadata__"] = meta
    h = json.dumps(out, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(dst, "wb") as g:
        g.write(struct.pack("<Q", len(h)))
        g.write(h)
        for d in blobs:
            g.write(d)
    return changed


def main():
    args = sys.argv[1:]
    qr = bool(args) and args[0] == "--quantize-router"
    if qr:
        args = args[1:]
    if len(args) != 2:
        sys.exit(__doc__)
    src, dst = args
    os.makedirs(dst, exist_ok=True)
    cfg = json.load(open(os.path.join(src, "config.json")))
    q = cfg.get("quantization") or cfg.get("quantization_config")
    if not q or q.get("bits") != 4 or any(isinstance(v, dict) for v in q.values()):
        sys.exit("source must be a uniform 4-bit MLX snapshot")
    mods = []
    for fn in sorted(os.listdir(src)):
        s, d = os.path.join(src, fn), os.path.join(dst, fn)
        if os.path.isdir(s) or fn == "config.json":
            continue
        if os.path.exists(d):
            os.remove(d)
        if fn.endswith(".safetensors"):
            c = quantize_router(s, d) if qr else regate(s, d)
            mods += c
            print(f"{fn}: {len(c)} {'routers' if qr else 'gates'}", flush=True)
        else:
            try:
                os.link(s, d)
            except OSError:
                shutil.copy2(s, d)
    if not mods:
        sys.exit("no gates found")
    if qr:  # still uniform 4-bit: the routers now follow the global setting
        json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=4)
        print(f"{len(mods)} routers quantized to 4 bits -> {dst}")
        return
    for k in ("quantization", "quantization_config"):
        if k in cfg:
            for m in mods:
                cfg[k][m] = {"group_size": cfg[k].get("group_size", 64), "bits": 8}
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=4)
    print(f"{len(mods)} gates re-encoded as 8-bit codes -> {dst}")


if __name__ == "__main__":
    main()
