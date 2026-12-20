#!/usr/bin/env python3
"""Reference for the Muse Glimmer 1.5 exactness checks.

The reference is the Hugging Face transformers modeling code for Muse Glimmer (transformers.models.muse_glimmer,
transformers 5.27.1) run in bf16, with the official INT4 checkpoint dequantized to its trained bf16 weights exactly as
packed_quant_config.json defines it (bf16((q + offset) * scale)). That is the W4A16 model eryth serves. The full bf16
model (~59 GB) does not fit a 48 GB Mac, so the layers are built and run one at a time. Attention is computed in fp32
in query chunks (scores, softmax and the weighted sum; the output rounded to bf16), registered as an attention
implementation so the decoder layer's own code runs unchanged. The LM head runs in fp32 on the bf16 final norm, then
the output multiplier and the soft cap, so logits are not rounded to bf16 before the comparison.

  glimmer_ref.py layers --model DIR --dump FILE [--device mps]
      per-layer relative L2 on the engine's own inputs: eryth --dump-layers FILE --dump-at L,.. writes H before and
      after each half of the dumped layers; each half is recomputed from the engine's input to it
  glimmer_ref.py tf --model DIR --ids PROMPT --tokens OUT [--logits ENGINE_LOGITS] [--device mps]
      teacher-forced: the prompt plus the engine's greedy tokens (eryth --out) through the reference; agreement of
      the reference argmax with every engine token, the first divergence, the logprob gap (reference top minus the
      engine token) and, with eryth --dump-logits, |dlogprob| over the reference's top-20 tokens the engine also has

      --features NAME.npy, once per image token of the prompt: the image's rows (glimmer_vision_ref.py tower), which take
      the place of the token's embedding

Prints one JSON line. Needs torch, transformers 5.27.1 (or later with muse_glimmer), safetensors, numpy.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open
from transformers import AttentionInterface
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm, MuseGlimmerTextDecoderLayer, MuseGlimmerTextRotaryEmbedding)

PRE = "model.language_model."
QCHUNK = 256


def fp32_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None, **kw):
    """Causal (and sliding-window) attention in fp32, query chunks; the eager implementation's mask (a key is visible
    when q - window < k <= q). Returns [b, s, heads, d] bf16 as the interface expects."""
    b, hq, s, d = query.shape
    hk, skv = key.shape[1], key.shape[2]
    g = hq // hk
    off = skv - s
    out = torch.empty(b, s, hq, d, dtype=query.dtype, device=query.device)
    for c0 in range(0, s, QCHUNK):
        cs = min(QCHUNK, s - c0)
        qpos = torch.arange(off + c0, off + c0 + cs, device=query.device)
        lo = 0 if sliding_window is None else max(0, off + c0 - sliding_window + 1)
        hi = off + c0 + cs
        q = query[:, :, c0:c0 + cs].float()
        k = key[:, :, lo:hi].float().repeat_interleave(g, dim=1)
        v = value[:, :, lo:hi].float().repeat_interleave(g, dim=1)
        sc = (q @ k.transpose(-1, -2)) * scaling
        kpos = torch.arange(lo, hi, device=query.device)
        mask = kpos[None, :] > qpos[:, None]
        if sliding_window is not None:
            mask |= kpos[None, :] <= qpos[:, None] - sliding_window
        sc.masked_fill_(mask, float("-inf"))
        o = torch.softmax(sc, dim=-1) @ v
        out[:, c0:c0 + cs] = o.transpose(1, 2).to(query.dtype)
    return out, None


AttentionInterface.register("eryth_fp32", fp32_attention)


class Weights:
    def __init__(self, model, device):
        self.dir, self.device = model, device
        self.where = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
        self.files = {}
        cfg = json.load(open(os.path.join(model, "config.json")))
        if cfg.get("quantization_config", {}).get("quant_method") != "fractional_q4":
            sys.exit("needs the official INT4 checkpoint (quant_method fractional_q4)")
        self.gs = cfg["quantization_config"]["group_size"]
        self.text = cfg["text_config"]

    def raw(self, name):
        f = self.where[name]
        if f not in self.files:
            self.files[f] = safe_open(os.path.join(self.dir, f), framework="pt")
        return self.files[f].get_tensor(name)

    def deq(self, base, rows=None):
        """bf16 weight of an INT4 linear, exactly as packed_quant_config.json dequantizes it (optionally some rows)"""
        p, s, o = (self.raw(base + x) for x in (".weight_packed", ".weight_scale", ".weight_offset"))
        if rows is not None:
            p, s, o = p[rows], s[rows], o[rows]
        p = p.to(self.device)
        n, k2 = p.shape
        q = torch.stack([p & 0x0F, p >> 4], dim=-1).reshape(n, 2 * k2)
        w = (q.float().view(n, -1, self.gs) + o.to(self.device).float()[..., None]) * s.to(self.device).float()[..., None]
        return w.view(n, 2 * k2).to(torch.bfloat16)

    def layer(self, cfg, i):
        p = f"{PRE}layers.{i}."
        sd = {}
        for m in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj", "self_attn.o_proj",
                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]:
            sd[m + ".weight"] = self.deq(p + m)
        for n in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"]:
            sd[n + ".weight"] = self.raw(p + n + ".weight").to(self.device)
        with torch.device("meta"):
            lay = MuseGlimmerTextDecoderLayer(cfg, i)
        lay.load_state_dict(sd, assign=True, strict=True)
        return lay.eval()


def config(w):
    cfg = MuseGlimmerTextConfig(**w.text)
    cfg._attn_implementation = "eryth_fp32"
    return cfg


def attn_half(lay, h, pe):
    a, _ = lay.self_attn(hidden_states=lay.input_layernorm(h), position_embeddings=pe, attention_mask=None)
    return h + lay.post_attention_layernorm(a)


def mlp_half(lay, h):
    return h + lay.post_feedforward_layernorm(lay.mlp(lay.pre_feedforward_layernorm(h)))


def rel_l2(ref, eng):
    r, e = ref.float(), eng.float()
    v = ((r - e).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-30)).cpu().numpy()
    return {"mean": float(v.mean()), "median": float(np.median(v)), "max": float(v.max())}


def pos_emb(cfg, n, device):
    rot = MuseGlimmerTextRotaryEmbedding(cfg).to(device)
    x = torch.zeros(1, n, 1, dtype=torch.bfloat16, device=device)
    return rot(x, torch.arange(n, device=device)[None])


def bf16_from_raw(buf, n, d, device):
    a = np.frombuffer(buf, dtype=np.uint16).reshape(n, d)
    return torch.from_numpy(a.astype(np.int16)).view(torch.bfloat16).to(device)[None]


def ref_desc(a):
    import transformers
    return {"code": "transformers.models.muse_glimmer " + transformers.__version__, "torch": torch.__version__,
            "device": a.device, "dtype": "bf16 activations, fp32 attention and LM head",
            "weights": "INT4 checkpoint dequantized to its trained bf16 values"}


@torch.no_grad()
def cmd_layers(a):
    w = Weights(a.model, a.device)
    cfg = config(w)
    meta = json.load(open(a.dump + ".json"))
    n, d, layers = meta["tokens"], meta["hid"], meta["layers"]
    blk = n * d * 2
    if os.path.getsize(a.dump) != blk * (2 * len(layers) + 1):
        sys.exit("dump size does not match its .json")
    f = open(a.dump, "rb")

    def get(slot):
        f.seek(slot * blk)
        return bf16_from_raw(f.read(blk), n, d, a.device)

    pe = pos_emb(cfg, n, a.device)
    res = []
    for i, l in enumerate(layers):
        if l == 0:
            hin = get(2 * len(layers))
        elif l - 1 in layers:
            hin = get(2 * layers.index(l - 1) + 1)
        else:
            continue
        lay = w.layer(cfg, l)
        mid, out = get(2 * i), get(2 * i + 1)
        pel = None if cfg.layer_types[l] == "full_attention" else pe
        r = {"layer": l, "type": cfg.layer_types[l],
             "attn_half": rel_l2(attn_half(lay, hin, pel), mid),
             "mlp_half": rel_l2(mlp_half(lay, mid), out)}
        res.append(r)
        print(json.dumps(r), file=sys.stderr)
        del lay
    print(json.dumps({"kind": "glimmer-ref-layers", "tokens": n, "reference": ref_desc(a), "layers": res}))


@torch.no_grad()
def cmd_tf(a):
    w = Weights(a.model, a.device)
    cfg = config(w)
    prompt = [int(x) for x in open(a.ids).read().replace(",", " ").split()]
    toks = [int(x) for x in open(a.tokens).read().split()]
    feats = [torch.from_numpy(np.load(f)) for f in a.features or []]
    pad = json.load(open(os.path.join(a.model, "config.json")))["image_token_id"] if feats else None
    if feats:
        if prompt.count(pad) != len(feats):
            sys.exit(f"{prompt.count(pad)} image tokens in the prompt, {len(feats)} --features")
        it = iter(feats)
        prompt = [t for x in prompt for t in ([x] * len(next(it)) if x == pad else [x])]
    seq = prompt + toks[:-1]
    n, P = len(seq), len(prompt)
    t0 = time.time()
    uniq, inv = torch.unique(torch.tensor(seq), return_inverse=True)
    emb = w.deq(PRE + "embed_tokens", rows=uniq)[inv.to(a.device)][None]
    h = MuseGlimmerRMSNorm(eps=cfg.rms_norm_eps, with_scale=False)(emb)
    if feats:
        h[0, torch.tensor(prompt + toks[:-1]) == pad] = torch.cat(feats).to(h)
    pe = pos_emb(cfg, n, a.device)
    for l in range(cfg.num_hidden_layers):
        lay = w.layer(cfg, l)
        h = lay(h, position_embeddings=pe if cfg.layer_rope_theta[l] else None, attention_mask=None)
        del lay
        if a.device == "mps":
            torch.mps.empty_cache()
        print(f"layer {l} {time.time() - t0:.0f}s", file=sys.stderr)
    norm = MuseGlimmerRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight.data = w.raw(PRE + "norm.weight").float()
    norm = norm.to(a.device)
    hn = norm(h[0, P - 1:])  # the rows that predict the engine's tokens
    logits = torch.zeros(hn.shape[0], cfg.vocab_size, device=a.device)
    for r0 in range(0, cfg.vocab_size, 32768):
        r1 = min(cfg.vocab_size, r0 + 32768)
        logits[:, r0:r1] = hn.float() @ w.deq("lm_head", rows=slice(r0, r1)).float().T
    cap = cfg.final_logit_softcapping
    logits = torch.tanh(logits * cfg.output_multiplier / cap) * cap
    lp = torch.log_softmax(logits.cpu().double(), dim=-1)
    eng = [json.loads(x) for x in open(a.logits)] if a.logits else None
    agree, first_div, gaps, dl = 0, None, [], []
    for i, t in enumerate(toks):
        top = int(torch.argmax(lp[i]))
        if top == t:
            agree += 1
        elif first_div is None:
            first_div = i
        gaps.append(float(lp[i, top] - lp[i, t]))
        if eng and i < len(eng):
            e = {int(k): v - eng[i]["logz"] for k, v in eng[i]["top"]}
            dl += [abs(float(lp[i, k]) - e[k]) for k in torch.topk(lp[i], 20).indices.tolist() if k in e]
    out = {"kind": "glimmer-ref-tf", "prompt": P, "tokens": len(toks), "agree": agree,
           "identical_prefix": first_div if first_div is not None else len(toks),
           "max_logprob_gap": max(gaps), "largest_gaps": sorted([round(g, 4) for g in gaps if g > 0], reverse=True)[:10],
           "top20_abs_dlogprob_mean": (sum(dl) / len(dl)) if dl else None,
           "top20_abs_dlogprob_max": max(dl) if dl else None, "seconds": round(time.time() - t0, 1),
           "reference": ref_desc(a)}
    print(json.dumps(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("layers", "tf"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
        if name == "layers":
            p.add_argument("--dump", required=True)
        else:
            p.add_argument("--ids", required=True)
            p.add_argument("--tokens", required=True)
            p.add_argument("--logits")
            p.add_argument("--features", action="append")
    a = ap.parse_args()
    {"layers": cmd_layers, "tf": cmd_tf}[a.cmd](a)


if __name__ == "__main__":
    main()
