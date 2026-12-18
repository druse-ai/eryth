#!/usr/bin/env python3
"""mlx-vlm reference for the eryth engine (run in a venv with mlx-vlm main).

  ref.py mkids  --model M --depth N --out ids.txt          chat prompt of ~N tokens (code summarisation request)
                the legacy prompts of the M4 Max rows; new benchmarks use tools/prompts.py (docs/benchmarks.md)
  ref.py tfdir  --model M --ids ids.txt --gen 64 --out DIR
                mlx-vlm greedy, full float32 logits of every step saved as a tools/kv_compare.py --ref dir, so engine
                builds are scored teacher-forced on one shared token stream (mlx-vlm's own)
  ref.py gen    --model M --ids ids.txt --gen 128 --out tok.txt [--top top.txt]
                greedy via mlx_vlm.generate.generate_step (temperature 0); prints prefill/decode timing as JSON
  ref.py layers --model M --ids ids.txt --out h.npy         hidden state (4 x 2048) after every layer, last prompt token
  ref.py logits --model M --ids ids.txt --tokens tok.txt --top top.txt
                teacher-forced: top-5 logits for each position of the engine's output (divergence analysis)
Set MLX_MAX_MB_PER_BUFFER in the environment to compare MLX command-buffer settings.
"""
import argparse
import glob
import json
import os
import sys
import time

import mlx.core as mx
import numpy as np


# default for rows without --results: the gitignored .scratch/, like tools/bench.sh; pass --results results.jsonl to
# add to the published file
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".scratch", "results.jsonl")


def append_row(row, path=None):
    import machine_state  # tools/machine_state.py: hardware description, not the host name
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "machine": machine_state.describe(machine_state.host_facts("")),
           **row}
    print(json.dumps(row))
    if path == "-":
        return
    path = path or RESULTS
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def load(path):
    from mlx_vlm import load as vlm_load
    t = time.perf_counter()
    model, processor = vlm_load(path)
    print(f"[ref] loaded in {time.perf_counter() - t:.1f}s", file=sys.stderr)
    return model, processor


def tokenizer_of(processor):
    return processor.tokenizer if hasattr(processor, "tokenizer") else processor


def cmd_mkids(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    import mlx_vlm
    root = os.path.dirname(mlx_vlm.__file__)
    files = sorted(glob.glob(os.path.join(root, "models", "qwen*", "*.py"))) + sorted(glob.glob(os.path.join(root, "generate", "*.py")))
    text = ""
    for f in files:
        text += f"\n# file: {os.path.relpath(f, root)}\n" + open(f).read()
    ask = "Read the following Python source and explain, step by step, what the Qwen4 decode path does.\n\n"
    msgs = lambda body: [{"role": "user", "content": ask + body}]

    def enc(body):
        ids = tok.apply_chat_template(msgs(body), add_generation_prompt=True, tokenize=True)
        if not isinstance(ids, list):
            ids = ids["input_ids"]
        return list(ids)
    lo, hi = 0, len(text)
    # binary search the text length so the templated prompt has ~depth tokens
    while hi - lo > 64:
        mid = (lo + hi) // 2
        n = len(enc(text[:mid]))
        if n < a.depth:
            lo = mid
        else:
            hi = mid
    ids = enc(text[:lo])
    open(a.out, "w").write(" ".join(map(str, ids)) + "\n")
    print(f"[ref] {len(ids)} prompt tokens -> {a.out}", file=sys.stderr)


def read_ids(p):
    return [int(x) for x in open(p).read().replace(",", " ").split()]


def cmd_gen(a):
    from mlx_vlm.generate.ar import generate_step
    model, processor = load(a.model)
    ids = read_ids(a.ids)
    if a.warmup:  # untimed warm-up on the first N prompt tokens + 8 generated, like eryth --warmup
        for i, _ in enumerate(generate_step(mx.array([ids[:a.warmup]]), model, None, None, max_tokens=8,
                                            temperature=0.0)):
            if i >= 7:
                break
        # no mx.clear_cache() here: it emptied MLX's buffer cache right before the timer, so the timed prefill
        # paid for fresh allocations that the warm-up had just made (about 0.5 % slower prefill, M4 Pro 2K)
    inp = mx.array([ids])
    out, tops, tt = [], [], []
    t0 = time.perf_counter()
    t1 = None
    for i, (tok, lp) in enumerate(generate_step(inp, model, None, None, max_tokens=a.gen, temperature=0.0,
                                                  **({"prefill_step_size": a.prefill_step} if a.prefill_step else {}))):
        if i == 0:
            t1 = time.perf_counter()
        tt.append(time.perf_counter())
        out.append(int(tok))
        if a.top and lp is not None:
            v = lp.reshape(-1).astype(mx.float32)
            idx = mx.argpartition(-v, 5)[:5]
            vals = v[idx]
            order = mx.argsort(-vals)
            tops.append([(int(idx[j]), float(vals[j])) for j in order.tolist()])
        if len(out) >= a.gen:
            break
    t2 = time.perf_counter()
    open(a.out, "w").write("\n".join(map(str, out)) + "\n")
    if a.top:
        with open(a.top, "w") as f:
            for i, tp in enumerate(tops):
                f.write(f"{i} " + " ".join(f"{k}:{v:.5f}" for k, v in tp) + "\n")
    n = len(out) - 1
    # decode tok/s after warm-up, defined as in src/engine.mm: over the decoded tokens' times (tt[0] is the first
    # token, which comes from prefill), skip the first W intervals after the first decoded token. That leaves out the
    # first W + 1 = 9 decode intervals, the same as the engine. Before this, ref.py measured from tt[W] and left out 8.
    W = 8
    td = tt[1:]
    warm = (len(td) - 1 - W) / (td[-1] - td[W]) if len(td) > W + 1 else None
    import mlx_vlm
    append_row({"kind": "mlx-vlm", "mlx_vlm_version": getattr(mlx_vlm, "__version__", "?"), "mlx_version": mx.__version__,
                "bits": a.bits, "ids": os.path.basename(a.ids), "tag": a.tag, "prompt": len(ids), "gen": n,
                "warmup": a.warmup, "prefill_step_size": a.prefill_step or 2048,
                "prefill_s": round(t1 - t0, 4), "prefill_tps": round(len(ids) / (t1 - t0), 2),
                "decode_s": round(t2 - t1, 4), "decode_tps": round(n / (t2 - t1), 3),
                "decode_tps_after_warmup": round(warm, 3) if warm else None, "warm_skip_intervals": W + 1,
                "ms_per_token": round(1e3 * (t2 - t1) / max(n, 1), 3),
                "max_mb_per_buffer": os.environ.get("MLX_MAX_MB_PER_BUFFER"),
                "peak_gb": round(mx.get_peak_memory() / 1e9, 2), "with_top_logprobs": bool(a.top),
                "tokens_file": a.out}, a.results)


def cmd_layers(a):
    from mlx_vlm.models.qwen4_exp import language as L
    model, processor = load(a.model)
    ids = read_ids(a.ids)
    caps = []
    orig = L.Qwen4ExpBatchInvariantForward._layer

    def hooked(self, layer, hidden, *args, **kw):
        out = orig(self, layer, hidden, *args, **kw)
        caps.append(out[0, -1].astype(mx.float32))
        return out

    orig_call = L.Qwen4ExpDecoderLayer.__call__

    def hooked_call(self, *args, **kw):
        out = orig_call(self, *args, **kw)
        caps.append(out[0, -1].astype(mx.float32))
        return out

    L.Qwen4ExpDecoderLayer.__call__ = hooked_call
    L.Qwen4ExpBatchInvariantForward._layer = hooked
    lm = model.language_model
    cache = lm.make_cache()
    if a.split:
        # prompt[:-split] in one prefill call, then the rest one token at a time (decode path)
        lg = lm(mx.array([ids[:-a.split]]), cache=cache).logits
        mx.eval(lg)
        for t in ids[-a.split:]:
            caps.clear()
            logits = lm(mx.array([[t]]), cache=cache).logits
            mx.eval(logits, caps)
    else:
        logits = lm(mx.array([ids]), cache=cache).logits
    mx.eval(logits, caps)
    h = np.stack([np.array(c) for c in caps[-40:]])
    np.save(a.out, h)
    lg = np.array(logits[0, -1].astype(mx.float32))
    top = np.argsort(-lg)[:5]
    print("[ref] last-token top5:", [(int(i), float(lg[i])) for i in top], file=sys.stderr)
    print(f"[ref] saved {h.shape} -> {a.out}", file=sys.stderr)


def cmd_probe(a):
    """Run reference layer L (prefill path, fresh cache) on the engine's own input to that layer and
    compare the engine's output after the attention half and after the whole layer, for every token."""
    from mlx_vlm.models.qwen4_exp import language as L
    from mlx_vlm.models.qwen3_5.language import _create_qwen3_5_ssm_mask
    model, processor = load(a.model)
    ids = read_ids(a.ids)
    n = len(ids)
    raw = np.fromfile(a.probe, dtype=np.uint16).reshape(3, n, 8192)
    bf = lambda x: mx.array(x.astype(np.uint32) << 16).view(mx.float32).astype(mx.bfloat16)
    pre, mid_e, post_e = bf(raw[0])[None], bf(raw[1])[None], bf(raw[2])[None]
    lm = model.language_model
    layer = lm.model.layers[a.layer]
    cache = lm.make_cache()[a.layer]
    inputs = mx.array([ids])
    mask = _create_qwen3_5_ssm_mask(pre, cache) if layer.is_linear else L._create_qwen4_exp_attention_mask(pre, cache)
    h = pre
    if "ple" in layer:
        h = h + layer.ple(h, inputs, cache, mask)
    mixed, hi, iw = layer.attn_hyper_connection(h)
    if layer.is_linear:
        br = layer.linear_attn(mixed, mask=mask, cache=cache)
    else:
        br = layer.self_attn(mixed, mask=mask, cache=cache, position_ids=None)
    mid = hi + (br[..., None, :] * iw[..., None]).reshape(hi.shape)
    mixed2, hi2, iw2 = layer.mlp_hyper_connection(mid)
    br2 = layer.mlp(mixed2)
    post = hi2 + (br2[..., None, :] * iw2[..., None]).reshape(hi2.shape)
    # MoE half on the engine's own mid input, to separate the halves
    mixed3, hi3, iw3 = layer.mlp_hyper_connection(mid_e)
    post_on_e = hi3 + (layer.mlp(mixed3)[..., None, :] * iw3[..., None]).reshape(hi3.shape)
    # same MoE half, but top-8 ties broken by lowest expert id (engine semantics)
    moe = layer.mlp
    g = mx.softmax(moe.gate(mixed3), axis=-1, precise=True)
    gn = np.array(g[0].astype(mx.float32))
    order = np.argsort(-gn, axis=-1, kind="stable")[:, ::-1][:, ::-1]  # placeholder
    order = np.lexsort((-np.arange(gn.shape[1])[None].repeat(len(gn), 0), -gn), axis=-1)  # value desc, id desc
    ties = int(np.sum(gn[np.arange(len(gn)), order[:, 7]] == gn[np.arange(len(gn)), order[:, 8]]))
    inds = mx.array(order[None, :, :8].astype(np.int32))
    sc = mx.take_along_axis(g, inds, axis=-1)
    sc = sc / sc.sum(axis=-1, keepdims=True)
    y = (moe.switch_mlp(mixed3, inds) * sc[..., None]).sum(axis=-2)
    y = y + moe._shared_expert_scale(mixed3) * moe.shared_expert(mixed3)
    post_tie = hi3 + (y[..., None, :] * iw3[..., None]).reshape(hi3.shape)
    mx.eval(mid, post, post_on_e, post_tie)
    print(f"  tokens with a bf16 tie at the 8th/9th expert: {ties}")

    def rel(e, r, name):
        e = np.array(e[0].astype(mx.float32)); r = np.array(r[0].astype(mx.float32))
        d = np.linalg.norm(e - r, axis=-1) / np.maximum(np.linalg.norm(r, axis=-1), 1e-30)
        w = int(np.argmax(d))
        print(f"  {name:18s} rel L2 mean {d.mean():.3e} median {np.median(d):.3e} max {d.max():.3e} (token {w}) last {d[-1]:.3e}")
        return d
    print(f"layer {a.layer} ({'delta' if layer.is_linear else 'attention'}), {n} tokens")
    rel(pre + (mid - pre) * 0, pre, "pre (self)")
    rel(mid_e, mid, "attn half")
    rel(post_e, post_on_e, "moe half")
    rel(post_e, post_tie, "moe half high-id tie")
    rel(post_e, post, "whole layer")


def cmd_logits(a):
    """Teacher-force prompt + a token sequence (e.g. the engine's output) through mlx-vlm and report, per step,
    whether the given token is mlx-vlm's greedy choice and the logit gap when it is not."""
    model, processor = load(a.model)
    ids = read_ids(a.ids)
    toks = read_ids(a.tokens)
    lm = model.language_model
    cache = lm.make_cache()
    # all but the last prompt token in one prefill call (not generate_step's prefill_step_size chunks of 2048, so the
    # reference prefill here can differ from `ref.py gen` in summation order), then token by token
    mx.eval(lm(mx.array([ids[:-1]]), cache=cache).logits)
    feed = [ids[-1]] + toks[:-1]
    agree, gaps, rows = 0, [], []
    for i, t in enumerate(feed):
        lg = lm(mx.array([[t]]), cache=cache).logits[0, -1]
        lp = lg - mx.logsumexp(lg, keepdims=True)
        v = np.array(lp.astype(mx.float32))
        best = int(np.argmax(v))
        gap = float(v[best] - v[toks[i]])
        agree += best == toks[i]
        if best != toks[i]:
            gaps.append((i, gap))
        top = np.argsort(-v)[:3]
        rows.append(f"{i} given {toks[i]} ref_best {best} gap {gap:.4f} top " + " ".join(f"{int(k)}:{v[k]:.4f}" for k in top))
    open(a.top, "w").write("\n".join(rows) + "\n")
    append_row({"kind": "correctness", "run_id": a.run_id, "ids": os.path.basename(a.ids), "tokens": a.tokens,
                "steps": len(feed), "teacher_forced_agree": agree,
                "max_logprob_gap": round(max([g for _, g in gaps], default=0.0), 4),
                "disagree": [(i, round(g, 4)) for i, g in gaps]}, a.results)


def cmd_tfdir(a):
    model, processor = load(a.model)
    ids = read_ids(a.ids)
    lm = model.language_model
    cache = lm.make_cache()
    os.makedirs(a.out, exist_ok=True)
    mx.eval(lm(mx.array([ids[:-1]]), cache=cache).logits)  # same split as cmd_logits / generate_step
    t, toks = ids[-1], []
    for i in range(a.gen):
        v = np.array(lm(mx.array([[t]]), cache=cache).logits[0, -1].astype(mx.float32))
        v.tofile(os.path.join(a.out, f"step_{i}.bin"))
        t = int(np.argmax(v))
        toks.append(t)
    json.dump({"runtime": "mlx-vlm", "model": a.model, "tf_tokens": toks, "greedy": toks},
              open(os.path.join(a.out, "run.json"), "w"))
    print(f"[ref] {a.gen} steps of logits in {a.out}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("mkids"); p.add_argument("--model", required=True); p.add_argument("--depth", type=int, required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("gen"); p.add_argument("--model", required=True); p.add_argument("--ids", required=True)
    p.add_argument("--gen", type=int, default=128); p.add_argument("--out", required=True); p.add_argument("--top")
    p.add_argument("--prefill-step", type=int, default=0)
    p.add_argument("--warmup", type=int, default=0, help="untimed warm-up prompt tokens (eryth uses 1024)")
    p.add_argument("--bits", type=int, default=4); p.add_argument("--tag", default=""); p.add_argument("--results")
    p = sub.add_parser("layers"); p.add_argument("--model", required=True); p.add_argument("--ids", required=True); p.add_argument("--out", required=True)
    p.add_argument("--split", type=int, default=0)
    p = sub.add_parser("probe"); p.add_argument("--model", required=True); p.add_argument("--ids", required=True)
    p.add_argument("--probe", required=True); p.add_argument("--layer", type=int, required=True)
    p = sub.add_parser("logits"); p.add_argument("--model", required=True); p.add_argument("--ids", required=True)
    p.add_argument("--tokens", required=True); p.add_argument("--top", required=True)
    p.add_argument("--run-id", default=""); p.add_argument("--results")
    p = sub.add_parser("tfdir"); p.add_argument("--model", required=True); p.add_argument("--ids", required=True)
    p.add_argument("--gen", type=int, default=64); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"mkids": cmd_mkids, "gen": cmd_gen, "layers": cmd_layers, "probe": cmd_probe, "logits": cmd_logits,
     "tfdir": cmd_tfdir}[a.cmd](a)


if __name__ == "__main__":
    main()
