#!/usr/bin/env python3
"""Extract the multi-token-prediction (MTP) head of Qwen4-35B-A3B and quantize it to the engine's MLX layout.

The mlx-community conversions drop the `mtp.*` tensors. This tool reads them from the original checkpoint with HTTP
range requests (only the bytes of the 31 mtp tensors, 1.7 GB in bf16, not the shards that hold them), and writes
one safetensors file that `eryth --mtp-weights FILE` loads next to the main snapshot.

  python mtp_extract.py --bits 4 --out mtp-4bit.safetensors [--repo Qwen/Qwen4-35B-A3B] [--revision main]
                        [--cache DIR] [--keep-cache]

Layout written (keys keep the `mtp.` prefix):
  - Linear weights: MLX affine quantization (mx.quantize, group 64, `--bits`), as `.weight/.scales/.biases`, like
    the main model's mlx-lm layout.
  - The fused experts `mlp.experts.gate_up_proj` [256, 1024, 2048] are split into `mlp.switch_mlp.gate_proj` (rows
    0-511) and `up_proj` (rows 512-1023); `experts.down_proj` becomes `mlp.switch_mlp.down_proj` (as mlx-vlm's
    qwen4_exp_mtp sanitize does).
  - Each hyper-connection's `input_mix_weight_down` [256, 8192] and `block_inject_weight` [4, 8192] are concatenated
    into one [260, 8192] matrix, as in the mlx-lm main model.
  - The router `mlp.gate.weight` stays bf16 (mlx-vlm's quant_predicate keeps it unquantized; the main 4-bit model
    does the same).
  - Norm weights stay bf16 as in the checkpoint, zero-centred: the engine multiplies by (1 + w).

Needs mlx and numpy (any mlx-vlm venv). Quantization runs on the CPU device.
"""
import argparse
import json
import os
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np


def hf_get(url, token, a=None, b=None, tries=6):
    h = {"User-Agent": "mtp_extract"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    if a is not None:
        h["Range"] = f"bytes={a}-{b - 1}"
    err = None
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=600).read()
        except Exception as e:  # transient network errors: back off and retry
            err = e
            time.sleep(2 * (i + 1))
    raise err


def fetch(repo, rev, cache, token):
    """Download every mtp.* tensor as raw bf16 (uint16) .npy files in cache; resumable."""
    base = f"https://huggingface.co/{repo}/resolve/{rev}/"
    idx = json.loads(hf_get(base + "model.safetensors.index.json", token))["weight_map"]
    names = sorted(k for k in idx if k.startswith("mtp."))
    if not names:
        sys.exit(f"{repo}: no mtp.* tensors in the index")
    headers = {}
    for n in names:
        p = cache / (n + ".npy")
        if p.exists():
            continue
        f = idx[n]
        if f not in headers:
            hl = struct.unpack("<Q", hf_get(base + f, token, 0, 8))[0]
            headers[f] = (8 + hl, json.loads(hf_get(base + f, token, 8, 8 + hl)))
        off, h = headers[f]
        m = h[n]
        if m["dtype"] != "BF16":
            sys.exit(f"{n}: dtype {m['dtype']}, expected BF16 (use the bf16 repo, not -FP8)")
        a, b = m["data_offsets"]
        step = 256 << 20
        raw = b"".join(hf_get(base + f, token, off + s, off + min(b, s + step)) for s in range(a, b, step))
        tmp = cache / (n + ".tmp.npy")
        np.save(tmp, np.frombuffer(raw, np.uint16).reshape(m["shape"]))
        tmp.rename(p)
        print(f"  {n} {m['shape']}", file=sys.stderr, flush=True)
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--bits", type=int, choices=(4, 8), required=True)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", help="raw tensor cache (default: <out>.raw/)")
    ap.add_argument("--keep-cache", action="store_true", help="keep the raw bf16 tensors after writing --out")
    a = ap.parse_args()

    import mlx.core as mx
    mx.set_default_device(mx.cpu)

    token = os.environ.get("HF_TOKEN")
    tp = Path.home() / ".cache/huggingface/token"
    if not token and tp.exists():
        token = tp.read_text().strip()
    cache = Path(a.cache or a.out + ".raw")
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    names = fetch(a.repo, a.revision, cache, token)
    print(f"[mtp_extract] {len(names)} tensors fetched in {time.time() - t0:.0f}s", file=sys.stderr)

    def load(n):  # bf16 bits -> mx.bfloat16
        u = np.load(cache / (n + ".npy"))
        return mx.array(u.view(np.uint16)).view(mx.bfloat16)

    out = {}

    def quant(key, w):
        q, s, b = mx.quantize(w, group_size=a.group_size, bits=a.bits)
        out[key + ".weight"], out[key + ".scales"], out[key + ".biases"] = q, s, b

    done = set()
    for hc in ("mtp.layers.0.attn_hyper_connection", "mtp.layers.0.mlp_hyper_connection"):
        down, inj = hc + ".input_mix_weight_down.weight", hc + ".block_inject_weight.weight"
        quant(hc + ".input_mix_weight_down", mx.concatenate([load(down), load(inj)], axis=0))
        done |= {down, inj}
    gu = "mtp.layers.0.mlp.experts.gate_up_proj"
    w = load(gu)
    f = w.shape[1] // 2
    quant("mtp.layers.0.mlp.switch_mlp.gate_proj", w[:, :f, :])
    quant("mtp.layers.0.mlp.switch_mlp.up_proj", w[:, f:, :])
    quant("mtp.layers.0.mlp.switch_mlp.down_proj", load("mtp.layers.0.mlp.experts.down_proj"))
    done |= {gu, "mtp.layers.0.mlp.experts.down_proj"}
    for n in names:
        if n in done:
            continue
        w = load(n)
        if w.ndim == 1 or n.endswith("mlp.gate.weight"):
            out[n] = w                                   # norms (zero-centred) and the router: bf16 as is
        else:
            quant(n[: -len(".weight")], w)
    mx.eval(out)
    meta = {"format": "eryth-mtp", "source": f"{a.repo}@{a.revision}", "bits": str(a.bits),
            "group_size": str(a.group_size), "norms": "zero-centred checkpoint weights (multiply by 1 + w)"}
    mx.save_safetensors(a.out, out, metadata=meta)
    nb = os.path.getsize(a.out)
    print(f"[mtp_extract] wrote {a.out}: {len(out)} tensors, {nb / 1e6:.1f} MB, {a.bits}-bit", file=sys.stderr)
    if not a.keep_cache:
        for p in cache.glob("*.npy"):
            p.unlink()
        cache.rmdir()


if __name__ == "__main__":
    main()
