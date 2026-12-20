#!/usr/bin/env python3
"""Do images keep the engine's guarantees? On the real model, with the images in fixtures/vision (stdlib only):
split prefills, snapshots and truncate give the same full next-token logits, byte for byte, as one fresh prefill;
every drafter gives the plain greedy tokens; text prompts are untouched by images before them; a refused image leaves
the state as it was.

  vision_check.py --model SNAPSHOT_DIR [--exe build/eryth] [--mtp-weights FILE] [--dflash DIR] [--gen 64]

Run it under the GPU lock. Prints one JSON row at the end.
"""
import argparse
import base64
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

PICS = Path(__file__).resolve().parent.parent / "fixtures" / "vision"


class Engine:
    def __init__(self, a, dump):
        args = [a.exe, "serve", "--preset", "none", "--model", a.model, "--ctx", "8192", "--dump-dir", dump]
        args += (["--mtp-weights", a.mtp_weights] if a.mtp_weights else []) + (["--dflash", a.dflash] if a.dflash else [])
        self.dump = dump
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def raw(self, **req):
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        out = self.p.stdout.readline()
        if not out:
            sys.exit(f"engine exited after {req.get('cmd')}")
        return json.loads(out)

    def __call__(self, cmd, **req):
        r = self.raw(cmd=cmd, **req)
        if not r.get("ok"):
            sys.exit(f"{cmd} failed: {r}")
        return r

    def prefill(self, piece):
        ids, images = piece
        return self("prefill", ids=ids, path="batched", **({"images": images} if images else {}))

    def state(self, *pieces):
        self("reset")
        for p in pieces:
            self.prefill(p)
        return self.logits()

    def logits(self):
        self("logits", k=1, dump="row.f32")
        p = Path(self.dump) / "row.f32"
        b = p.read_bytes()
        p.unlink()
        return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--exe", default="build/eryth")
    ap.add_argument("--mtp-weights")
    ap.add_argument("--dflash")
    ap.add_argument("--gen", type=int, default=64)
    a = ap.parse_args()
    cfg = json.loads((Path(a.model) / "config.json").read_text())
    pad = cfg["image_token_id"]
    if cfg["model_type"] == "muse_glimmer":  # the marks of an image, a user message and the start of a reply; the preprocessing
        marks, eot = ("<|image_start|>", "<|image_end|>"), "<|eot|>"
        begin, tail = "<|start|>user<|message|>", "<|eot|><|start|>assistant to=user<|message|>"
        last = 2  # a pass of one token runs the decode kernels, which round differently, with or without images
        side, helper = 28, ("glimmer", "28", "784", "3211264")
        modes = [(f"dflash {k}", {"dflash": k}) for k in (3, 7, 15)] if a.dflash else []
    else:
        marks, eot = ("<|vision_start|>", "<|vision_end|>"), "<|im_end|>"
        begin, tail = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        last = 1
        side, helper = 32, ("qwen", "32", "65536", "4194304")
        modes = [("lookup", {"spec": 3})] + ([(f"mtp {k}", {"mtp": k}) for k in (1, 2, 3)] if a.mtp_weights else [])
        modes += [(f"dflash {k}", {"dflash": k}) for k in (3, 7)] if a.dflash else []
    # token ids from the server's own formatting
    h = subprocess.Popen([a.exe, "server", "--harness", "--model", a.model], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def enc(s):
        h.stdin.write(json.dumps({"op": "encode", "text": s}) + "\n")
        h.stdin.flush()
        return json.loads(h.stdout.readline())["ids"]

    (start,), (end,) = enc(marks[0]), enc(marks[1])

    def image(name):
        r = subprocess.run([a.exe, "server", "--image-helper", *helper], input=(PICS / name).read_bytes(),
                           capture_output=True, check=True).stdout
        w, hh = struct.unpack("<II", r[:8])
        n = w // side * (hh // side)
        im = {"at": 1, "width": w, "height": hh, "hash": hashlib.sha256(r).hexdigest(), "rgb": base64.b64encode(r[8:]).decode()}
        return [start] + [pad] * n + [end], [im]

    def join(*pieces):
        ids, ims = [], []
        for i, m in pieces:
            ims += [{**x, "at": x["at"] + len(ids)} for x in m]
            ids = ids + i
        return ids, ims

    text = lambda s: (enc(s), [])
    stop = enc(eot)
    head, ask = text(begin), text("Describe the pictures in detail." + tail)
    A, B, C = image("shapes.png"), image("text.png"), image("photo.jpg")  # A and C have the same size
    plain = text(begin + "Write a short story about a lighthouse keeper." + tail)

    fails, rows = 0, {}

    def check(name, ok):
        nonlocal fails
        fails += not ok
        rows[name] = bool(ok)
        print(f"{'PASS' if ok else 'FAIL'} {name}", flush=True)

    with tempfile.TemporaryDirectory(prefix="vision_check_") as tmp:
        e = Engine(a, tmp)
        check("info says the model takes images", e("info")["vision"] is True)
        gen = lambda **k: e("generate", max_tokens=a.gen, stop_ids=stop, **({"mtp": 0} | k))
        t0 = e.state(plain)
        tg = gen()["ids"]
        full = e.state(join(head, A, B, ask))
        check("images change the logits", full != e.state(join(head, C, B, ask)))
        check("split prefill: one image per piece", e.state(join(head, A), B, ask) == full)
        check("split prefill: text and images apart", e.state(head, A, B, ask) == full)
        check(f"split prefill: last {last} alone", e.state(join(head, A, B, (ask[0][:-last], [])), (ask[0][-last:], [])) == full)
        # snapshots: after image A, go on with B, come back, go on with something else, come back again
        e.state(join(head, A))
        e("snapshot", name="a")
        e.prefill(join(B, ask))
        check("continue after a snapshot", e.logits() == full)
        gen()
        e("restore", name="a")
        e.prefill(join(C, ask))
        other = e.logits()
        check("restore, then another image", other == e.state(join(head, A, C, ask)))
        e("restore", name="a")
        e.prefill(join(B, ask))
        check("restore, then the first one again", e.logits() == full)
        e("truncate", n=len(head[0]) + len(A[0]))
        e.prefill(join(B, ask))
        check("truncate to the snapshot", e.logits() == full)
        # same ids, other pixels: the snapshot of A is no prefix of a state that holds C
        e.state(join(head, C, B))
        check("truncate tells images apart", e.raw(cmd="truncate", n=len(head[0]) + len(A[0])).get("ok") is False)
        # drafters
        e.state(join(head, A, B, ask))
        want = gen()["ids"]
        for name, k in modes:
            e.state(join(head, A, B, ask))
            r = e("generate", max_tokens=a.gen, stop_ids=stop, **k)
            rows[f"{name} accepted"] = [r.get("spec_accepted"), r.get("spec_drafted")]
            check(f"{name} = plain greedy ({len(want)} tokens, {r.get('spec_accepted')} of {r.get('spec_drafted')} drafts kept)",
                  r["ids"] == want and (name == "lookup" or (r.get("spec_drafted") or 0) > 0))
        # refused images: the state stays
        e.state(join(head, A))
        ids, (im,) = B
        for what, bad in (("too few tokens", (ids[:-2], [im])), ("not on image tokens", (ids, [{**im, "at": 0}])),
                          ("wrong size", (ids, [{**im, "width": im["width"] + side}])), ("short pixels", (ids, [{**im, "rgb": im["rgb"][:-4]}])),
                          ("odd size", (ids, [{**im, "width": im["width"] * 2, "height": im["height"] // 2 + side // 2}]))):
            check(f"refuses an image: {what}", e.raw(cmd="prefill", ids=bad[0], images=bad[1]).get("ok") is False)
        e.prefill(join(B, ask))
        check("state unchanged by refused images", e.logits() == full)
        check("text after images: logits", e.state(plain) == t0)
        check("text after images: greedy tokens", gen()["ids"] == tg)
        e.p.stdin.close()
        e.p.wait(60)
    h.stdin.close()
    print(json.dumps({"kind": "vision_check", "gen": a.gen, "results": rows, "fails": fails}))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
