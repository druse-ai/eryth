#!/usr/bin/env python3
"""Tests of tools/glimmer_convert.py on a small made-up checkpoint. Needs numpy.  python3 tools/test_glimmer_convert.py"""
import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glimmer_convert as G  # noqa: E402

N, K = 768, 1024
P = "model.language_model.layers.0."
DOWN, UP, NORM, VIS = P + "mlp.down_proj", P + "mlp.up_proj", P + "input_layernorm.weight", "model.vision_adapter.weight"
DT = {np.dtype(np.uint8): "U8", np.dtype(np.float16): "F16", np.dtype(np.uint16): "BF16"}


def bf(x):
    return (G.to_bf16(x).view(np.uint32) >> 16).astype(np.uint16)


def write(d, tensors):
    os.makedirs(d)
    head, off = {}, 0
    for k, v in tensors.items():
        head[k] = {"dtype": DT[v.dtype], "shape": list(v.shape), "data_offsets": [off, off + v.nbytes]}
        off += v.nbytes
    h = json.dumps(head).encode()
    with open(os.path.join(d, "m.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(v.tobytes() for v in tensors.values()))
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": dict.fromkeys(tensors, "m.safetensors")}, f)


def read(d):
    with open(os.path.join(d, "m.safetensors"), "rb") as f:
        return f.read()


def record(d):
    with open(os.path.join(d, "conversion.json")) as f:
        return json.load(f)


class Convert(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        r = np.random.default_rng(1)
        self.w = {m: G.to_bf16(r.standard_normal((N, K), dtype=np.float32) * 0.02) for m in (DOWN, UP)}
        self.rest = {NORM: bf(r.standard_normal(N, dtype=np.float32)), VIS: bf(r.standard_normal((4, 4), dtype=np.float32))}
        # "trained" INT4: the rounded weights with 2% of the codes moved
        self.q = {}
        t = {}
        for m, w in self.w.items():
            q, s, o = G.quantize(w)
            q = np.clip(q.astype(int) + (r.random(q.shape) < 0.02) * r.choice([-1, 1], q.shape), 0, 15).astype(np.uint8)
            self.q[m] = (q, s, o)
            t |= {m + ".weight_packed": G.pack(q), m + ".weight_scale": s, m + ".weight_offset": o}
        self.dir = {x: os.path.join(self.tmp.name, x) for x in ("base", "edited", "int4", "out")}
        write(self.dir["int4"], t | self.rest)
        write(self.dir["base"], {m + ".weight": bf(w) for m, w in self.w.items()} | self.rest)
        self.p = np.linalg.qr(r.standard_normal((N, 2), dtype=np.float32))[0]

    def run_cmd(self, fn, **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            fn(types.SimpleNamespace(int4=self.dir["int4"], out=self.dir["out"], **kw))

    def transfer(self, edited, rest=None):
        write(self.dir["edited"], {m + ".weight": bf(w) for m, w in (self.w | edited).items()} | (rest or self.rest))
        self.run_cmd(G.cmd_transfer, base=self.dir["base"], edited=self.dir["edited"], seed=0)

    def test_pack_round_trip(self):
        q = self.q[DOWN][0]
        self.assertTrue(np.array_equal(G.unpack(G.pack(q)), q))
        self.assertEqual(G.pack(np.array([[3, 12]], np.uint8))[0, 0], 0xC3)  # the even column is the low nibble

    def test_bf16_ties_to_even(self):
        x = np.array([0x3F808000, 0x3F818000, 0x3F808001], np.uint32).view(np.float32)
        self.assertEqual((G.to_bf16(x).view(np.uint32) >> 16).tolist(), [0x3F80, 0x3F82, 0x3F81])

    def test_transfer_ablation(self):
        s = 1.2
        self.transfer({DOWN: self.w[DOWN] - s * self.p @ (self.p.T @ self.w[DOWN])})
        info = record(self.dir["out"])
        self.assertEqual(list(info["tensors"]), [DOWN])
        n = info["tensors"][DOWN]
        self.assertEqual(n["rank"], 2)
        np.testing.assert_allclose(n["strengths"], [s, s], atol=0.02)
        out, q4 = G.Source(self.dir["out"]), G.Source(self.dir["int4"])
        w4, w = G.dequantize(*G.int4(q4, DOWN)), G.dequantize(*G.int4(out, DOWN))
        want = (1 - s) * self.p.T @ w4  # the projection of the INT4 matrix itself
        self.assertLess(np.linalg.norm(self.p.T @ w - want), 0.05 * np.linalg.norm(self.p.T @ w4))
        for k in q4.t:  # everything but the codes of the edited matrix is untouched
            self.assertEqual(out.raw(k) == q4.raw(k), k != DOWN + ".weight_packed", k)

    def test_transfer_added_low_rank(self):
        c = np.random.default_rng(2).standard_normal((2, K), dtype=np.float32) * 0.03
        self.transfer({UP: self.w[UP] + self.p @ c})
        n = record(self.dir["out"])["tensors"][UP]
        self.assertNotIn("strengths", n)
        w4, w = (G.dequantize(*G.int4(G.Source(self.dir[x]), UP)) for x in ("int4", "out"))
        self.assertLess(np.linalg.norm(self.p.T @ (w - w4) - c), 0.05 * np.linalg.norm(c))

    def test_transfer_is_deterministic(self):
        e = {DOWN: self.w[DOWN] - self.p @ (self.p.T @ self.w[DOWN])}
        self.transfer(e)
        a = read(self.dir["out"])
        self.dir |= {"edited": self.dir["edited"] + "2", "out": self.dir["out"] + "2"}
        self.transfer(e)
        self.assertEqual(a, read(self.dir["out"]))

    def test_transfer_refuses(self):
        noise = np.random.default_rng(3).standard_normal((N, K), dtype=np.float32) * 0.001
        with self.assertRaisesRegex(SystemExit, "not low-rank"):
            self.transfer({DOWN: self.w[DOWN] + noise})
        self.assertFalse(os.path.exists(self.dir["out"]))  # an unfinished output never has the final name
        self.dir |= {"edited": self.dir["edited"] + "2", "out": self.dir["out"] + "2"}
        with self.assertRaisesRegex(SystemExit, "not one of the quantized"):
            self.transfer({}, self.rest | {NORM: self.rest[NORM] ^ 1})

    def test_plain(self):
        self.run_cmd(G.cmd_plain, src=self.dir["base"])
        out = G.Source(self.dir["out"])
        for m, w in self.w.items():
            for got, want in zip(G.int4(out, m), G.quantize(w)):
                self.assertTrue(np.array_equal(got, want))
            q, s, o = G.int4(out, m)
            err = np.abs(G.dequantize(q, s, o) - w)
            self.assertLess((err / np.repeat(s.astype(np.float32), 256, 1)).max(), 0.6)
        self.assertEqual(out.raw(NORM), self.rest[NORM].tobytes())

    def test_other_shapes_refused(self):
        write(self.dir["edited"], {DOWN + ".weight": bf(self.w[DOWN])} | self.rest)
        with self.assertRaisesRegex(SystemExit, "differ from the INT4"):
            self.run_cmd(G.cmd_plain, src=self.dir["edited"])


if __name__ == "__main__":
    unittest.main()
