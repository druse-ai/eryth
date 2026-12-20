#!/usr/bin/env python3
"""Convert a bf16 Muse Glimmer 1.5 checkpoint to Meta's INT4 layout (fractional_q4), the one eryth loads.

Meta's INT4 weights are quantization-aware-trained: they are not the bf16 checkpoint rounded. So there are two modes.

  glimmer_convert.py transfer --base SRC --edited SRC --int4 DIR --out DIR
      For a checkpoint that is the original bf16 model plus a low-rank edit of some matrices (directional ablation, a
      merged LoRA). Finds the changed tensors, recovers each edit from (edited - base), applies it to Meta's trained
      INT4 matrix and moves codes on Meta's own grid: scales and offsets stay, every other tensor stays byte-identical.
      Stops if a changed tensor is not a quantized matrix or its edit is not low-rank.
  glimmer_convert.py plain --src SRC --int4 DIR --out DIR
      Any bf16 checkpoint of this architecture, quantized with the formula of Meta's qat_quantization_spec.json. No
      quantization-aware training happens, so it costs quality (docs/glimmer-convert.md).
  glimmer_convert.py check --int4 DIR
      Requantizes Meta's dequantized weights with the plain formula: shows that the formula and the layout are Meta's.

SRC is a directory or a Hugging Face repo as ORG/NAME@REVISION, read tensor by tensor with HTTP range requests, so no
bf16 file is ever on disk. DIR of --int4 is Meta's INT4 checkpoint. The output starts as a copy of it (a clone on
APFS, which takes space only for the tensors that change) and keeps its shards, names, offsets and index. The vision
shard is copied: transfer checks that the edit does not touch it, plain cannot check and says so.

transfer: an edit moves most weights by far less than one 4-bit step, so rounding the edited INT4 matrix to nearest
would drop it. Instead a code moves by the steps between the rounded edited and the rounded original bf16 weight on
Meta's grid; then a few codes, picked at random with probability |what is left| / step, cancel the rounding error in
the edit's own output subspace. If the edit is W' = W - P M P'W (a projection with strengths M), the same projection
is applied to the INT4 matrix; otherwise the low-rank difference is added to it.

Reads only safetensors data and JSON, never code from a model repo. Needs numpy. OUT/conversion.json records the
sources and the numbers per tensor.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

GS = 256
PIECE = 16 << 20
NET = ThreadPoolExecutor(24)
CPU = ThreadPoolExecutor(os.cpu_count() or 8)
EXTRA = ["LICENSE", "USAGE_POLICY.md", "config.json", "generation_config.json", "chat_template.jinja", "tokenizer.json",
         "tokenizer_config.json", "processor_config.json", "packed_quant_config.json", "qat_quantization_spec.json",
         "model.safetensors.index.json"]


# ---------------------------------------------------------------- safetensors, local or over HTTP

class Source:
    """The tensors of a sharded safetensors checkpoint, read by byte range."""

    def __init__(self, spec):
        self.spec, self.base = spec, None
        if not os.path.isdir(spec):
            repo, _, rev = spec.partition("@")
            if repo.count("/") != 1 or len(rev) != 40:
                sys.exit(f"{spec}: neither a directory nor ORG/NAME@REVISION with a full 40-digit revision")
            self.base = f"https://huggingface.co/{repo}/resolve/{rev}/"
        index = json.loads(self._all("model.safetensors.index.json"))["weight_map"]
        self.t = {}
        for f in sorted(set(index.values())):
            if "/" in f or not f.endswith(".safetensors"):
                sys.exit(f"{spec}: bad file name in the index: {f}")
            n = struct.unpack("<Q", self._range(f, 0, 8))[0]
            if n > 100_000_000:
                sys.exit(f"{spec}/{f}: header length {n}")
            for k, v in json.loads(self._range(f, 8, 8 + n)).items():
                if k != "__metadata__":
                    if index.get(k) != f:
                        sys.exit(f"{spec}/{f}: tensor {k} is not in the index")
                    a, b = v["data_offsets"]
                    self.t[k] = (f, 8 + n + a, 8 + n + b, v["dtype"], v["shape"])
        if set(self.t) != set(index):
            sys.exit(f"{spec}: the index names tensors that no shard holds")

    def _all(self, f):
        if self.base is None:
            with open(os.path.join(self.spec, f), "rb") as h:
                return h.read()
        return self._http(f, None)

    def _http(self, f, rng):
        h = {"User-Agent": "glimmer_convert"}
        if rng:
            h["Range"] = f"bytes={rng[0]}-{rng[1] - 1}"
        for i in range(8):
            try:
                with urllib.request.urlopen(urllib.request.Request(self.base + f, headers=h), timeout=60) as r:
                    d = r.read()
                if rng and len(d) != rng[1] - rng[0]:
                    raise OSError(f"{f}: {len(d)} bytes of {rng[1] - rng[0]}")
                return d
            except Exception as e:  # a transient network error: back off and retry
                err = e
                time.sleep(1.5 ** i)
        raise err

    def _range(self, f, a, b):
        if self.base is None:
            with open(os.path.join(self.spec, f), "rb") as h:
                h.seek(a)
                d = h.read(b - a)
            if len(d) != b - a:
                sys.exit(f"{self.spec}/{f}: truncated")
            return d
        return self._http(f, (a, b))

    def futures(self, name):
        f, a, b, _, _ = self.t[name]
        return [NET.submit(self._range, f, o, min(b, o + PIECE)) for o in range(a, b, PIECE)]

    def raw(self, name, futures=None):
        return b"".join(x.result() for x in (futures or self.futures(name)))

    def bf16(self, name, futures=None):
        _, _, _, dt, shape = self.t[name]
        if dt != "BF16":
            sys.exit(f"{self.spec}: {name} is {dt}, expected BF16")
        return from_bf16(np.frombuffer(self.raw(name, futures), np.uint16).reshape(shape))


def from_bf16(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def to_bf16(x):
    """float32 to the nearest bf16, ties to even, as float32"""
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)


# ---------------------------------------------------------------- fractional_q4

def by_rows(fn, n, *out):
    """fn(a, b) over row ranges on all cores"""
    step = max(1, -(-n // (4 * (os.cpu_count() or 8))))
    list(CPU.map(lambda a: fn(a, min(n, a + step)), range(0, n, step)))
    return out


def quantize(w):
    """(codes, scale, offset): the formula of qat_quantization_spec.json, weights"""
    n, k = w.shape
    q, s, o = np.empty((n, k), np.uint8), np.empty((n, k // GS), np.float16), np.empty((n, k // GS), np.float16)

    def rows(a, b):
        x = w[a:b].reshape(b - a, -1, GS)
        low, high = x.min(-1), x.max(-1)
        span = np.where(high - low > 0, high - low, np.abs(high))
        s[a:b] = np.maximum(span / np.float32(15), np.float32(2.0 ** -24)).astype(np.float16)
        sf = s[a:b].astype(np.float32)
        o[a:b] = (low / sf).astype(np.float16)
        q[a:b] = np.clip(np.rint(x / sf[..., None] - o[a:b].astype(np.float32)[..., None]), 0, 15).reshape(b - a, k)
    by_rows(rows, n)
    return q, s, o


def dequantize(q, s, o):
    w = np.empty(q.shape, np.float32)

    def rows(a, b):
        x = q[a:b].reshape(b - a, -1, GS).astype(np.float32)
        w[a:b] = to_bf16((x + o[a:b].astype(np.float32)[..., None]) * s[a:b].astype(np.float32)[..., None]).reshape(b - a, -1)
    by_rows(rows, q.shape[0])
    return w


def unpack(p):
    return np.stack([p & 15, p >> 4], -1).reshape(p.shape[0], -1)


def pack(q):
    return q[:, 0::2] | (q[:, 1::2] << 4)


def int4(src, name):
    """(codes, scale, offset) of a packed matrix"""
    p, s, o = (np.frombuffer(src.raw(f"{name}.weight_{x}"), t).reshape(src.t[f"{name}.weight_{x}"][4])
               for x, t in (("packed", np.uint8), ("scale", np.float16), ("offset", np.float16)))
    return unpack(p), s, o


# ---------------------------------------------------------------- the edit

def find_edit(base, edited, name, kmax=16):
    """(P, M or None, C, numbers): edited - base = P C with orthonormal P [N, r]; M when C = -M P'base"""
    d = edited - base
    rng = np.random.default_rng(0)
    y = d @ rng.standard_normal((d.shape[1], kmax), dtype=np.float32)
    for _ in range(3):
        y = d @ (d.T @ np.linalg.qr(y)[0])
    u = np.linalg.qr(y)[0]
    uu, sv, _ = np.linalg.svd(u.T @ d, full_matrices=False)
    gap = sv[:-1] / np.maximum(sv[1:], 1e-30)
    r = int(np.argmax(gap)) + 1
    if gap[r - 1] < 5:
        sys.exit(f"{name}: the edit is not low-rank (singular values {np.round(sv, 4).tolist()}): use plain")
    p = u @ uu[:, :r]
    c, a = p.T @ d, p.T @ base
    m = -np.linalg.solve(a @ a.T, a @ c.T).T
    fit = float(np.linalg.norm(c + m @ a) / np.linalg.norm(c))
    num = {"rank": r, "rel_change": float(np.linalg.norm(d) / np.linalg.norm(base)), "singular_gap": float(gap[r - 1]),
           "projection_misfit": fit}
    if fit < 0.1:
        num["strengths"] = sorted(np.linalg.eigvals(m).real.round(4).tolist(), reverse=True)
        num["left_in_subspace_bf16"] = float(np.linalg.norm(p.T @ edited) / np.linalg.norm(a))
    return p, m if fit < 0.1 else None, c, num


def apply_edit(q, s, o, base, edited, p, m, c, seed, passes=3):
    """New codes on the same grid whose weights carry the edit, and the numbers of the change"""
    w = dequantize(q, s, o)
    a = p.T @ w
    c = c if m is None else -m @ a
    step = np.repeat(s.astype(np.float32), GS, axis=1)
    off = np.repeat(o.astype(np.float32), GS, axis=1)
    n = q.shape[0]
    new = np.empty(q.shape, np.int8)

    def cross(a0, b0):
        e, b = (np.clip(np.rint(x[a0:b0] / step[a0:b0] - off[a0:b0]), 0, 15) for x in (edited, base))
        new[a0:b0] = np.clip(q[a0:b0] + (e - b), 0, 15)
    by_rows(cross, n)
    left = c - p.T @ (dequantize(new.astype(np.uint8), s, o) - w)
    missed = float(np.linalg.norm(left) / np.linalg.norm(c))
    for k in range(passes):
        def rows(a0, b0):
            z = np.random.Generator(np.random.PCG64([seed, k, a0])).random((b0 - a0, q.shape[1]), dtype=np.float32)
            mv = np.floor((p[a0:b0] @ left) / step[a0:b0] + z)
            new[a0:b0] = np.clip(new[a0:b0] + mv, 0, 15)
        # fixed ranges: the random numbers must not depend on the number of cores
        list(CPU.map(lambda a0: rows(a0, min(n, a0 + 64)), range(0, n, 64)))
        wn = dequantize(new.astype(np.uint8), s, o)
        left = c - p.T @ (wn - w)
    ideal = w + p @ c
    return new.astype(np.uint8), {
        "codes_moved": float(np.mean(new != q)), "edit_missed_before_passes": missed,
        "edit_missed_in_subspace": float(np.linalg.norm(left) / np.linalg.norm(c)),
        "left_in_subspace_int4": float(np.linalg.norm(p.T @ wn) / np.linalg.norm(a)),
        "rel_change_wanted": float(np.linalg.norm(p @ c) / np.linalg.norm(w)),
        "rel_error_added": float(np.linalg.norm(wn - ideal) / np.linalg.norm(w))}


# ---------------------------------------------------------------- output

def start_output(src, out):
    """OUT.partial: a copy of Meta's checkpoint; returns {file: writable handle}. finish() gives it its name."""
    for d in (out, out + ".partial"):
        if os.path.exists(d):
            sys.exit(f"{d} exists")
    final, out = out, out + ".partial"
    os.makedirs(out)
    print(f"writing {out}, renamed to {final} when complete", flush=True)
    files = sorted({v[0] for v in src.t.values()})
    for f in files + [x for x in EXTRA if os.path.exists(os.path.join(src.spec, x))]:
        a, b = os.path.join(src.spec, f), os.path.join(out, f)
        if sys.platform != "darwin" or subprocess.run(["cp", "-c", a, b], stderr=subprocess.DEVNULL).returncode:
            shutil.copyfile(a, b)
    return {f: open(os.path.join(out, f), "r+b") for f in files}


def put(src, handles, name, data):
    f, a, b, _, _ = src.t[name]
    if len(data) != b - a:
        sys.exit(f"{name}: {len(data)} bytes, the layout has {b - a}")
    handles[f].seek(a)
    handles[f].write(data)


def finish(final, handles, info):
    sums, out = {}, final + ".partial"
    for f, h in handles.items():
        h.close()
        x = hashlib.sha256()
        with open(os.path.join(out, f), "rb") as r:
            while d := r.read(64 << 20):
                x.update(d)
        sums[f] = x.hexdigest()
    info["sha256"] = sums
    with open(os.path.join(out, "conversion.json"), "w") as h:
        json.dump(info, h, indent=1)
        h.write("\n")
    os.rename(out, final)


def matrices(src):
    return [k[:-len(".weight_packed")] for k in src.t
            if k.endswith(".weight_packed") and (k.startswith("model.language_model.") or k.startswith("lm_head."))]


def same_layout(src, q4):
    """The bf16 checkpoint must have exactly the tensors Meta's INT4 language model was made from, same shapes"""
    lm = {k: tuple(v[4]) for k, v in src.t.items() if k.startswith(("model.language_model.", "lm_head."))}
    want = {m + ".weight": (q4.t[m + ".weight_packed"][4][0], q4.t[m + ".weight_packed"][4][1] * 2) for m in matrices(q4)}
    for k, v in q4.t.items():
        if k.startswith(("model.language_model.", "lm_head.")) and v[3] == "BF16":
            want[k] = tuple(v[4])
    if lm != want:
        sys.exit(f"{src.spec}: language-model tensors differ from the INT4 checkpoint's: {sorted(set(lm.items()) ^ set(want.items()))[:6]}")


def cmd_transfer(a):
    q4, base, ed = Source(a.int4), Source(a.base), Source(a.edited)
    same_layout(base, q4)
    if {k: v[3:] for k, v in base.t.items()} != {k: v[3:] for k, v in ed.t.items()}:
        sys.exit("--base and --edited do not have the same tensors")
    quant = set(matrices(q4))
    handles = start_output(q4, a.out)
    info = {"tool": "glimmer_convert.py transfer", "base": a.base, "edited": a.edited, "seed": a.seed, "tensors": {}}
    names = sorted(base.t, key=lambda k: base.t[k][:2])
    ahead, same = [], 0
    t0 = time.time()
    todo = iter(names)
    while True:
        while len(ahead) < 4 and (k := next(todo, None)) is not None:
            ahead.append((k, base.futures(k), ed.futures(k)))
        if not ahead:
            break
        k, fb, fe = ahead.pop(0)
        rb, re = base.raw(k, fb), ed.raw(k, fe)
        if rb == re:
            same += 1
            continue
        m = k.removesuffix(".weight")
        if m not in quant or base.t[k][3] != "BF16":
            sys.exit(f"{k} changed, but it is not one of the quantized language-model matrices")
        b, e = (from_bf16(np.frombuffer(x, np.uint16).reshape(base.t[k][4])) for x in (rb, re))
        p, mm, c, num = find_edit(b, e, k)
        q, s, o = int4(q4, m)
        seed = int.from_bytes(hashlib.sha256(f"{a.seed}:{m}".encode()).digest()[:8], "little")
        new, n2 = apply_edit(q, s, o, b, e, p, mm, c, seed)
        put(q4, handles, m + ".weight_packed", pack(new).tobytes())
        info["tensors"][m] = num | n2
        print(f"{time.time() - t0:5.0f}s {m}: " + json.dumps(num | n2), flush=True)
    info["tensors_identical"] = same
    finish(a.out, handles, info)
    print(f"{len(info['tensors'])} tensors changed, {same} identical; wrote {a.out}")


def cmd_plain(a):
    q4, src = Source(a.int4), Source(a.src)
    same_layout(src, q4)
    handles = start_output(q4, a.out)
    info = {"tool": "glimmer_convert.py plain", "src": a.src, "vision": "copied from the INT4 checkpoint, not from src"}
    names = sorted((k for k in src.t if k.startswith(("model.language_model.", "lm_head."))), key=lambda k: src.t[k][:2])
    quant = set(matrices(q4))
    for k in names:
        m = k.removesuffix(".weight")
        if m in quant:
            q, s, o = quantize(src.bf16(k))
            for x, d in (("packed", pack(q)), ("scale", s), ("offset", o)):
                put(q4, handles, f"{m}.weight_{x}", d.tobytes())
        else:
            put(q4, handles, k, src.raw(k))
        print(k, flush=True)
    finish(a.out, handles, info)
    print(f"wrote {a.out}; its vision shard is the INT4 checkpoint's own, not converted from --src")


def cmd_check(a):
    q4 = Source(a.int4)
    tot = dict.fromkeys(("codes", "codes_equal", "groups", "scales_equal", "offsets_equal", "weights_equal"), 0)
    for m in matrices(q4):
        q, s, o = int4(q4, m)
        w = dequantize(q, s, o)
        q2, s2, o2 = quantize(w)
        tot["codes"] += q.size
        tot["codes_equal"] += int((q == q2).sum())
        tot["groups"] += s.size
        tot["scales_equal"] += int((s == s2).sum())
        tot["offsets_equal"] += int((o == o2).sum())
        tot["weights_equal"] += int((dequantize(q2, s2, o2) == w).sum())
    print(json.dumps(tot))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, args in (("transfer", ("base", "edited", "int4", "out")), ("plain", ("src", "int4", "out")), ("check", ("int4",))):
        p = sub.add_parser(name)
        for x in args:
            p.add_argument("--" + x, required=True)
        if name == "transfer":
            p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not os.path.isdir(a.int4):
        sys.exit("--int4: needs a local copy of Meta's INT4 checkpoint")
    {"transfer": cmd_transfer, "plain": cmd_plain, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
