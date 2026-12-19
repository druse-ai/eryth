#!/usr/bin/env python3
"""Compare eryth's image input with the reference implementations (docs/vision.md, Checks).

    vision_ref.py pixels --eryth BIN [IMAGE...]             preprocessing vs transformers' Qwen2VLImageProcessor
    vision_ref.py tower --model DIR --out DIR [IMAGE...]    transformers' vision tower on the CPU, fp32 and bf16:
                                                            writes NAME.f32.npy and NAME.bf16.npy (tokens x 2048)
    vision_ref.py compare --ref DIR --got DIR [IMAGE...]    eryth's features (NAME.bin, `--dump-vision`) vs those

Needs torch, torchvision, transformers==5.27.1, pillow, numpy (a scratch venv; nothing of it is used by eryth).
Without IMAGE arguments: every file in fixtures/vision.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
FACTOR, MIN, MAX = 32, 65536, 4194304  # patch 16 x merge 2, the model's smallest image, eryth's default cap


def images(a):
    return [Path(p) for p in a.images] or sorted(p for p in (REPO / "fixtures" / "vision").iterdir()
                                                 if p.suffix in (".png", ".jpg", ".webp", ".gif"))


def load_pil(path):
    """An image as the references load it: upright, RGB, transparency on white (qwen-vl-utils)."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path))
    if im.mode == "P":
        im = im.convert("RGBA" if "transparency" in im.info else "RGB")
    if im.mode == "RGBA":
        white = Image.new("RGB", im.size, (255, 255, 255))
        white.paste(im, mask=im.split()[3])
        return white
    return im.convert("RGB")


def processor(max_pixels=MAX):
    from transformers import Qwen2VLImageProcessor
    return Qwen2VLImageProcessor(size={"shortest_edge": MIN, "longest_edge": max_pixels}, patch_size=16, temporal_patch_size=2,
                                 merge_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3)


def eryth_rgb(binary, path, max_pixels=MAX):
    r = subprocess.run([binary, "server", "--image-helper", str(FACTOR), str(MIN), str(max_pixels)],
                       input=path.read_bytes(), capture_output=True)
    if r.returncode:
        sys.exit(f"{path.name}: {r.stderr.decode()}")
    w, h = np.frombuffer(r.stdout[:8], "<u4")
    return np.frombuffer(r.stdout[8:], np.uint8).reshape(h, w, 3)


def unpatch(pv, grid):
    """pixel_values -> the 8-bit RGB image they were made from, and whether both temporal copies agree."""
    _, gh, gw = [int(x) for x in grid]
    p = pv.reshape(gh // 2, gw // 2, 2, 2, 3, 2, 16, 16)
    same = bool((p[:, :, :, :, :, 0] == p[:, :, :, :, :, 1]).all())
    x = p[:, :, :, :, :, 0].transpose(0, 2, 5, 1, 3, 6, 4).reshape(gh * 16, gw * 16, 3)
    return np.rint((x * 0.5 + 0.5) * 255).astype(np.uint8), same


def cmd_pixels(a):
    bad = 0
    proc = processor()
    for path in images(a):
        out = proc(images=[load_pil(path)], return_tensors="np")
        ref, same = unpatch(out["pixel_values"], out["image_grid_thw"][0])
        got = eryth_rgb(a.eryth, path)
        ok = got.shape == ref.shape and same
        d = np.abs(got.astype(int) - ref.astype(int)) if ok else np.array([255])
        # another decoder may round a lossy file differently; everything else must be the same bytes
        lossy = path.suffix == ".jpg" or path.name.startswith("lossy")
        ok = ok and (d.mean() <= 1.0 and d.max() <= 24 if lossy else d.max() == 0)
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {path.name:16} {got.shape[1]}x{got.shape[0]}  max diff {d.max()}, mean {d.mean():.4f}"
              f"{' (lossy file: decoders differ)' if lossy else ''}")
    return bad


def cmd_tower(a):
    import torch
    from safetensors import safe_open
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    cfg = json.load(open(Path(a.model) / "config.json"))["vision_config"]
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    c = Qwen3_5VisionConfig(**{k: v for k, v in cfg.items() if k != "model_type"})
    c._attn_implementation = "eager"
    sd = {}
    for f in sorted(Path(a.model).glob("*.safetensors")):
        with safe_open(str(f), "pt") as s:
            for k in s.keys():
                if "vision_tower." in k:
                    sd[k.split("vision_tower.")[1]] = s.get_tensor(k)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    proc = processor()
    for dtype, tag in ((torch.float32, "f32"), (torch.bfloat16, "bf16")):
        with torch.device("meta"):
            m = Qwen3_5VisionModel(c)
        own = m.state_dict()
        fixed = {}
        for k, v in sd.items():
            if k == "patch_embed.proj.weight" and own[k].dim() == 5:
                v = v.reshape(own[k].shape)  # stored as a linear map of C, T, H, W
            assert own[k].shape == v.shape, (k, own[k].shape, v.shape)
            fixed[k] = v.to(dtype)
        missing = set(own) - set(fixed)
        assert not missing, missing
        m.load_state_dict(fixed, assign=True)
        for name, b in list(m.named_buffers()):  # inv_freq is not stored
            if b.is_meta:
                mod, leaf = m.get_submodule(name.rpartition(".")[0]), name.rpartition(".")[2]
                dim = mod.dim if hasattr(mod, "dim") else c.hidden_size // c.num_heads // 2
                setattr(mod, leaf, 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float) / dim)))
        m.eval()
        for path in images(a):
            out = proc(images=[load_pil(path)], return_tensors="pt")
            if out["image_grid_thw"].prod() > 8192:
                continue  # minutes on a CPU
            with torch.no_grad():
                r = m(out["pixel_values"].to(dtype), grid_thw=out["image_grid_thw"])
            f = r.pooler_output if hasattr(r, "pooler_output") else r[0]
            f = torch.cat(list(f)) if isinstance(f, (tuple, list)) else f
            np.save(Path(a.out) / f"{path.name}.{tag}.npy", f.to(torch.float32).numpy())
            print(f"{tag:4} {path.name:16} {tuple(f.shape)} rms {f.float().pow(2).mean().sqrt():.4f}", flush=True)
    return 0


def cmd_compare(a):
    bad = 0
    err = lambda x, r: float(np.sqrt(((x - r) ** 2).sum() / (r ** 2).sum()))
    cos = lambda x, r: float(((x * r).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(r, axis=1)).min())
    for path in images(a):
        ref, got = Path(a.ref) / f"{path.name}.f32.npy", Path(a.got) / f"{path.name}.bin"
        if not ref.exists() or not got.exists():
            continue
        r, half = np.load(ref), np.load(Path(a.ref) / f"{path.name}.bf16.npy")
        b = np.fromfile(got, np.uint16).astype(np.uint32) << 16
        g = b.view(np.float32).reshape(-1, r.shape[1])
        ok = g.shape == r.shape and err(g, r) <= err(half, r) and cos(g, r) >= 0.999
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {path.name:16} {len(g)} tokens: error vs fp32 {err(g, r):.2e} "
              f"(transformers in bf16: {err(half, r):.2e}), lowest cosine {cos(g, r):.6f} (bf16: {cos(half, r):.6f})")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pixels", "tower", "compare"])
    ap.add_argument("images", nargs="*")
    for f in ("--eryth", "--model", "--out", "--ref", "--got"):
        ap.add_argument(f)
    a = ap.parse_args()
    sys.exit(1 if {"pixels": cmd_pixels, "tower": cmd_tower, "compare": cmd_compare}[a.cmd](a) else 0)


if __name__ == "__main__":
    main()
