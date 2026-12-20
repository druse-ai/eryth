#!/usr/bin/env python3
"""Compare Muse Glimmer's image input with transformers (docs/glimmer-vision.md, Checks).

    glimmer_vision_ref.py pixels --eryth BIN [--out JSON] [IMAGE...]
                              preprocessing vs transformers' MuseGlimmerImageProcessor
    glimmer_vision_ref.py sizes --eryth BIN
                              the size rule on 400 random image sizes
    glimmer_vision_ref.py tower --model DIR --out DIR [IMAGE...]
                              transformers' tower, adapter and norm on the CPU, in fp32 and bf16: writes NAME.f32.npy and
                              NAME.bf16.npy (tokens x 6656)
    glimmer_vision_ref.py compare --ref DIR --got DIR [IMAGE...]
                              eryth's features (NAME.bin, `--dump-vision`) vs those
    glimmer_vision_ref.py ids --model DIR --text TEXT --out FILE IMAGE...
                              the prompt of transformers' processor, one image token per image, for `eryth --ids`

Needs torch, torchvision >= 0.27, transformers with muse_glimmer, pillow, numpy, safetensors (a scratch venv; nothing of
it is used by eryth). Without IMAGE arguments: every file in fixtures/vision.

transformers' muse_glimmer samples the position grid by (column, row), as Glimmer 1.0 needs. Glimmer 1.5's config says
use_ij_pos_encoding: (row, column). A transformers without that option is corrected here (ij_positions).
"""
import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np

from vision_ref import images, load_pil

FACTOR, TOKENS = 28, 4096  # patch 14 x merge 2, the model's largest image


def processor():
    from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor
    return MuseGlimmerImageProcessor()


def eryth_rgb(binary, raw, name, tokens=TOKENS):
    r = subprocess.run([binary, "server", "--image-helper", "glimmer", str(FACTOR), str(FACTOR ** 2), str(tokens * FACTOR ** 2)],
                       input=raw, capture_output=True)
    if r.returncode:
        sys.exit(f"{name}: {r.stderr.decode()}")
    w, h = np.frombuffer(r.stdout[:8], "<u4")
    return np.frombuffer(r.stdout[8:], np.uint8).reshape(h, w, 3)


def ref_size(w, h):
    """(width, height) by transformers' rule, and whether another grid is exactly as near to the aspect ratio. Which of
    those transformers takes depends on the order of a Python set; eryth takes the larger one."""
    from itertools import product
    from math import ceil, floor
    from transformers.models.muse_glimmer.image_processing_muse_glimmer import smart_resize
    rh, rw = smart_resize(h, w, FACTOR, TOKENS)
    gh, gw = h / FACTOR, w / FACTOR
    if gh * gw > TOKENS:
        gh = (TOKENS / (gw / gh)) ** 0.5
        gw = gh * ((w / FACTOR) / (h / FACTOR))
    near = {(a, b): abs(a / b - h / w) for a, b in product({floor(gh), ceil(gh)}, {floor(gw), ceil(gw)})
            if a >= 1 and b >= 1 and a * b <= TOKENS}
    best = [g for g, d in near.items() if d == min(near.values())]
    if len(best) < 2:
        return rw, rh, False
    assert (rh // FACTOR, rw // FACTOR) in best
    a, b = max(best, key=lambda g: g[0] * g[1])
    return b * FACTOR, a * FACTOR, True


def ref_pixels(path):
    """pixel_values and grid as the model gets them, with the larger of two equally near sizes."""
    import torch
    proc, im = processor(), load_pil(path)
    w, h, tie = ref_size(*im.size)
    out = proc(images=[im], return_tensors="pt")
    if tie and tuple(int(x) for x in out["image_grid_thw"][0][1:]) != (h // 14, w // 14):
        from torchvision.transforms.v2 import functional as F
        t = F.resize(F.pil_to_tensor(im), [h, w], interpolation=F.InterpolationMode.LANCZOS, antialias=True)
        x = (t[None].to(torch.float32) / 255 - 0.5) / 0.5
        pv, gh, gw = proc.patchify(x, 14, 2)
        return pv[0], torch.tensor([[1, gh, gw]])
    return out["pixel_values"], out["image_grid_thw"]


def cmd_pixels(a):
    bad, hashes = 0, {}
    for path in images(a):
        pv, grid = ref_pixels(path)
        _, gh, gw = [int(x) for x in grid[0]]
        p = pv.numpy().reshape(gh, gw, 2, 3, 14, 14)
        same = bool((p[:, :, 0] == p[:, :, 1]).all())
        ref = np.rint((p[:, :, 0].transpose(0, 3, 1, 4, 2).reshape(gh * 14, gw * 14, 3) * 0.5 + 0.5) * 255).astype(np.uint8)
        got = eryth_rgb(a.eryth, path.read_bytes(), path.name)
        ok = got.shape == ref.shape and same
        d = np.abs(got.astype(int) - ref.astype(int)) if ok else np.array([255])
        lossy = path.suffix in (".jpg", ".jpeg") or path.name.startswith("lossy")  # another decoder may round differently
        ok = ok and (d.mean() <= 1.0 and d.max() <= 24 if lossy else d.max() == 0)
        bad += not ok
        hashes[path.name] = [got.shape[1], got.shape[0], hashlib.sha256(got.tobytes()).hexdigest()]
        print(f"{'ok  ' if ok else 'FAIL'} {path.name:16} {got.shape[1]}x{got.shape[0]} (reference {ref.shape[1]}x{ref.shape[0]})  "
              f"max diff {d.max()}, mean {d.mean():.4f}{' (lossy file: decoders differ)' if lossy else ''}")
    if a.out and not bad:  # fixtures/vision/pixels-glimmer.json, for server/tests/test_vision.py
        rows = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in hashes.items()]
        Path(a.out).write_text("{\n" + ",\n".join(rows) + "\n}\n")
    return bad


def png(w, h):
    def chunk(k, b):
        return struct.pack(">I", len(b)) + k + b + struct.pack(">I", zlib.crc32(k + b))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(b"\0" * ((w + 1) * h))) + chunk(b"IEND", b""))


def cmd_sizes(a):
    import random
    rnd, bad, ties = random.Random(1), 0, 0
    for i in range(400):
        w = rnd.randrange(1, 4000)
        h = w if i % 8 == 0 else min(max(1, round(w * 2 ** rnd.uniform(-3, 3))), 5000)
        rw, rh, tie = ref_size(w, h)
        got = eryth_rgb(a.eryth, png(w, h), f"{w}x{h}").shape[1::-1]
        ties += tie
        if got != (rw, rh):
            bad += 1
            print(f"FAIL {w}x{h}: {got}, reference {(rw, rh)}")
    print(f"{'ok  ' if not bad else 'FAIL'} sizes: {400 - bad} of 400 ({ties} with two equally near grids: the larger one)")
    return bad


def unpack(get, has, name):
    """A tensor of Meta's INT4 package as bf16 (packed_quant_config.json, vision_encoder)."""
    import torch
    base = name.removesuffix(".weight")
    if has(base + ".weight_packed"):
        w = get(base + ".weight_packed")
        q = torch.stack([w & 15, w >> 4], -1).reshape(w.shape[0], -1, 32).float()
        x = q * get(base + ".weight_scale").float()[..., None] + get(base + ".weight_min").float()[..., None]
    elif has(base + ".weight_scale"):
        w = get(name)
        x = w.reshape(w.shape[0], -1, 32).float() * get(base + ".weight_scale").float()[..., None]
    else:
        return get(name).to(torch.bfloat16)
    return x.reshape(x.shape[0], -1).to(torch.bfloat16)


def ij_positions(tower):
    """Glimmer 1.5's (row, column) positions in a transformers that knows only 1.0's: it swaps the grid's sides before it
    samples the positions, so swap them once more."""
    e = tower.patch_embedder
    if hasattr(e, "use_ij_pos_encoding"):
        assert e.use_ij_pos_encoding
        return
    f = e.forward
    e.forward = lambda pixel_values, grid_thw=None, **kw: f(pixel_values, grid_thw[:, [0, 2, 1]], **kw)


def cmd_tower(a):
    import torch
    from safetensors import safe_open
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerModel
    raw = json.load(open(Path(a.model) / "config.json"))
    raw.pop("quantization_config", None)
    cfg = MuseGlimmerConfig(**raw)
    assert raw["vision_config"]["use_ij_pos_encoding"]
    cfg._attn_implementation = cfg.vision_config._attn_implementation = "sdpa"
    wm = json.load(open(Path(a.model) / "model.safetensors.index.json"))["weight_map"]
    files = {f: safe_open(str(Path(a.model) / f), "pt") for f in {v for k, v in wm.items() if k.startswith("model.vision_")}}
    get = lambda n: files[wm[n]].get_tensor(n)
    with torch.device("meta"):
        whole = MuseGlimmerModel(cfg)
    parts = torch.nn.ModuleDict({k: getattr(whole, k) for k in ("vision_tower", "vision_adapter", "vision_projection")})
    norm, shape = whole.perception_emb_norm, whole.config.text_config.hidden_size
    del whole
    sd = {k: unpack(get, wm.__contains__, "model." + k) for k in parts.state_dict()}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    ij_positions(parts["vision_tower"])
    for dtype, tag in ((torch.float32, "f32"), (torch.bfloat16, "bf16")):
        parts.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, assign=True)
        rot = parts["vision_tower"].rotary_emb  # its frequencies are not stored
        rot.inv_freq, rot.attention_scaling = rot.compute_axial_rope_parameters(cfg.vision_config)
        parts.eval()
        for path in images(a):
            pv, grid = ref_pixels(path)
            with torch.no_grad():
                h = parts["vision_tower"](pixel_values=pv.to(dtype), grid_thw=grid).last_hidden_state
                f = norm(parts["vision_projection"](parts["vision_adapter"](h)))
            assert f.shape[1] == shape
            np.save(Path(a.out) / f"{path.name}.{tag}.npy", f.to(torch.float32).numpy())
            print(f"{tag:4} {path.name:16} {tuple(f.shape)} rms {f.float().pow(2).mean().sqrt():.4f}", flush=True)
    return 0


def cmd_ids(a):
    from tokenizers import Tokenizer
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    d = Path(a.model)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = lambda m: sys.exit(m)
    env.globals["strftime_now"] = lambda f: __import__("datetime").datetime(2026, 1, 1).strftime(f)
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    tc = json.load(open(d / "tokenizer_config.json"))
    msg = [{"role": "user", "content": [{"type": "image"}] * len(a.images) + [{"type": "text", "text": a.text}]}]
    template = re.sub(r"{%-?\s*(end)?generation\s*-?%}", "", (d / "chat_template.jinja").read_text())  # training marks
    text = env.from_string(template).render(
        messages=msg, add_generation_prompt=True, bos_token=tc.get("bos_token"), eos_token=tc.get("eos_token"), reasoning_effort="low")
    text = text.replace("<|patch|>", "<|image_start|><|patch|><|image_end|>")  # MuseGlimmerProcessor.replace_image_token
    ids = Tokenizer.from_file(str(d / "tokenizer.json")).encode(text, add_special_tokens=False).ids
    Path(a.out).write_text(" ".join(map(str, ids)))
    print(json.dumps(text))
    return 0


def main():
    from vision_ref import cmd_compare
    cmds = {"pixels": cmd_pixels, "sizes": cmd_sizes, "tower": cmd_tower, "compare": cmd_compare, "ids": cmd_ids}
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=list(cmds))
    ap.add_argument("images", nargs="*")
    for f in ("--eryth", "--model", "--out", "--ref", "--got", "--text"):
        ap.add_argument(f)
    a = ap.parse_args()
    sys.exit(1 if cmds[a.cmd](a) else 0)


if __name__ == "__main__":
    main()
