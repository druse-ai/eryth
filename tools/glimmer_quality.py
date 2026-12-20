#!/usr/bin/env python3
"""Compare INT4 conversions of Muse Glimmer 1.5 (tools/glimmer_convert.py) with their bf16 models on fixed prompts.

  glimmer_quality.py --base SRC --int4 DIR --ids FILE [FILE...] [--edited SRC --transfer DIR] [--out FILE]

Runs the transformers decoder layers (transformers.models.muse_glimmer) on the CPU with fp32 activations and the exact
weights of each variant. All variants advance one layer at a time, so no bf16 checkpoint is ever whole in memory or on
disk; SRC as in glimmer_convert.py. Variants:

  base         the original bf16 checkpoint
  int4         Meta's INT4 checkpoint
  plain        base quantized by glimmer_convert.py plain
  edited       the edited bf16 checkpoint
  int4+edit    Meta's INT4 weights with the same edit in floating point, not quantized again: the best a transfer can do
  transfer     the checkpoint glimmer_convert.py transfer wrote
  edited-plain edited quantized by glimmer_convert.py plain

Per prompt and variant: perplexity over the prompt's tokens. Per pair: mean KL(reference || variant) over the whole
vocabulary and how often the top token is the same. One JSON line per prompt. Needs numpy, torch and
transformers >= 5.27.1.
"""
import argparse
import hashlib
import json
import sys
import time

import numpy as np
import torch
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm, MuseGlimmerTextDecoderLayer, MuseGlimmerTextRotaryEmbedding)

import glimmer_convert as G
import glimmer_ref  # registers the windowed fp32 attention  # noqa: F401

PRE = "model.language_model."
MATS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
NORMS = ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"]
PAIRS = [("base", "int4"), ("base", "plain"), ("edited", "int4+edit"), ("edited", "transfer"),
         ("edited", "edited-plain"), ("int4+edit", "transfer"), ("base", "edited"), ("int4", "transfer")]


class Variants:
    def __init__(self, a):
        self.base, self.q4 = G.Source(a.base), G.Source(a.int4)
        self.ed = G.Source(a.edited) if a.edited else None
        self.tr = G.Source(a.transfer) if a.transfer else None
        G.same_layout(self.base, self.q4)
        self.changed = None  # unknown: fetch every edited tensor and compare
        if self.ed and self.tr:  # transfer compared every byte of the two bf16 checkpoints already
            c = json.load(open(a.transfer + "/conversion.json"))
            if (c["base"], c["edited"]) != (a.base, a.edited):
                sys.exit("--transfer was made from other checkpoints")
            self.changed = {m + ".weight" for m in c["tensors"]}
        self.names = ["base", "int4", "plain"] + (["edited", "int4+edit", "edited-plain"] if self.ed else [])
        self.names += ["transfer"] if self.tr else []

    def prefetch(self, names):
        return {n: (self.base.futures(n), self.ed.futures(n) if self.edit_of(n) else None) for n in names}

    def edit_of(self, n):
        return self.ed and (self.changed is None or n in self.changed)

    def matrix(self, m, fut):
        """the matrix of every variant, fp32; variants that share weights share the array"""
        k = m + ".weight"
        rb = self.base.raw(k, fut[k][0])
        shape = self.base.t[k][4]
        b = G.from_bf16(np.frombuffer(rb, np.uint16).reshape(shape))
        w = G.dequantize(*G.int4(self.q4, m))
        pl = G.dequantize(*G.quantize(b))
        r = {"base": b, "int4": w, "plain": pl}
        if self.ed:
            re = self.ed.raw(k, fut[k][1]) if self.edit_of(k) else rb
            if re == rb:
                r |= {"edited": b, "int4+edit": w, "edited-plain": pl}
            else:
                e = G.from_bf16(np.frombuffer(re, np.uint16).reshape(shape))
                p, mm, c, _ = G.find_edit(b, e, m)
                r |= {"edited": e, "int4+edit": w + p @ (c if mm is None else -mm @ (p.T @ w)),
                      "edited-plain": G.dequantize(*G.quantize(e))}
        if self.tr:
            t = G.dequantize(*G.int4(self.tr, m))
            r["transfer"] = w if np.array_equal(t, w) else t
        return r

    def plain_tensor(self, name, fut):
        """a tensor Meta stores in bf16"""
        b, q = self.base.bf16(name, fut[name][0]), self.q4.bf16(name)
        r = {"base": b, "int4": q, "plain": b}
        if self.ed:
            e = self.ed.bf16(name, fut[name][1]) if self.edit_of(name) else b
            r |= {"edited": e, "int4+edit": q, "edited-plain": e}
        if self.tr:
            r["transfer"] = self.tr.bf16(name)
        return r


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--int4", required=True)
    ap.add_argument("--edited")
    ap.add_argument("--transfer")
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--out")
    ap.add_argument("--layers", type=int, help="stop after this many layers (a smoke test: the numbers mean nothing)")
    a = ap.parse_args()
    v = Variants(a)
    cfg = MuseGlimmerTextConfig(**json.load(open(a.int4 + "/config.json"))["text_config"])
    cfg._attn_implementation = "eryth_fp32"
    prompts = [[int(x) for x in open(f).read().replace(",", " ").split()] for f in a.ids]
    t0 = time.time()

    k = PRE + "embed_tokens"
    emb = v.matrix(k, v.prefetch([k + ".weight"]))
    norm0 = MuseGlimmerRMSNorm(eps=cfg.rms_norm_eps, with_scale=False)
    h = {n: [norm0(torch.from_numpy(emb[n][p][None])) for p in prompts] for n in v.names}
    del emb
    pos = []
    for p in prompts:
        rot = MuseGlimmerTextRotaryEmbedding(cfg)
        pos.append(rot(torch.zeros(1, len(p), 1), torch.arange(len(p))[None]))

    def names(i):
        return [f"{PRE}layers.{i}.{x}.weight" for x in MATS + NORMS]
    L = a.layers or cfg.num_hidden_layers
    nxt = v.prefetch(names(0))
    for i in range(L):
        fut, nxt = nxt, v.prefetch(names(i + 1)) if i + 1 < L else None
        w = {x: v.matrix(f"{PRE}layers.{i}.{x}", fut) for x in MATS}
        w |= {x: v.plain_tensor(f"{PRE}layers.{i}.{x}.weight", fut) for x in NORMS}
        for n in v.names:
            with torch.device("meta"):
                lay = MuseGlimmerTextDecoderLayer(cfg, i)
            lay.load_state_dict({f"{x}.weight": torch.from_numpy(np.require(w[x][n], requirements="W")) for x in w}, assign=True, strict=True)
            lay.eval()
            h[n] = [lay(x, position_embeddings=pe if cfg.layer_rope_theta[i] else None, attention_mask=None)
                    for x, pe in zip(h[n], pos)]
        print(f"layer {i} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)

    fut = v.prefetch(["lm_head.weight", PRE + "norm.weight"])
    head, fin = v.matrix("lm_head", fut), v.plain_tensor(PRE + "norm.weight", fut)
    cap = cfg.final_logit_softcapping
    out = open(a.out, "w") if a.out else sys.stdout
    for j, p in enumerate(prompts):
        tgt = torch.tensor(p[1:])
        lp = {}
        for n in v.names:
            norm = MuseGlimmerRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            norm.weight.data = torch.from_numpy(fin[n].copy())
            z = norm(h[n][j][0, :-1]) @ torch.from_numpy(head[n]).T
            lp[n] = torch.log_softmax((torch.tanh(z * cfg.output_multiplier / cap) * cap), dim=-1)
        row = {"kind": "glimmer-quality", "ids_sha256": hashlib.sha256(open(a.ids[j], "rb").read()).hexdigest(), "tokens": len(p),
               "layers": L, "base": a.base, "edited": a.edited,
               "perplexity": {n: round(float(torch.exp(-lp[n].gather(1, tgt[:, None]).mean())), 4) for n in v.names}}
        for r, n in PAIRS:
            if r in lp and n in lp:
                kl = (lp[r].exp() * (lp[r] - lp[n])).sum(-1)
                row[f"{r} || {n}"] = {"kl_mean": round(float(kl.mean()), 5), "kl_median": round(float(kl.median()), 5),
                                      "top1_same": round(float((lp[r].argmax(-1) == lp[n].argmax(-1)).float().mean()), 4)}
        print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main()
