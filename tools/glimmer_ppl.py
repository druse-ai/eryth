#!/usr/bin/env python3
"""Perplexity of a fixed prompt in eryth itself, plain, token by token through `eryth serve`.

  glimmer_ppl.py --model DIR --ids FILE [--tokens 512] [--start 64] [--exe build/eryth]

The first --start tokens are prefilled, then each next token's logprob is read from the full-vocabulary logits
(`logits` with `dump`) before that token is fed. Prints one JSON line. Needs numpy.
"""
import argparse
import json
import os
import subprocess
import tempfile

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--start", type=int, default=64)
    ap.add_argument("--exe", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "eryth"))
    a = ap.parse_args()
    with open(a.ids) as f:
        ids = [int(x) for x in f.read().replace(",", " ").split()]
    end = min(len(ids), a.start + a.tokens)
    if a.start < 1 or end <= a.start:
        ap.error(f"{a.ids} has {len(ids)} tokens, --start {a.start} leaves none to score")
    with tempfile.TemporaryDirectory() as tmp, subprocess.Popen(
            [a.exe, "serve", "--model", a.model, "--ctx", str(end + 64), "--exact-plain", "--quiet", "--dump-dir", tmp],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        def ask(**q):
            p.stdin.write(json.dumps(q) + "\n")
            p.stdin.flush()
            r = json.loads(p.stdout.readline() or '{"ok": false, "error": "the engine ended"}')
            if not r["ok"]:
                raise SystemExit(f"{q['cmd']}: {r['error']}")
            return r
        info = ask(cmd="info")
        ask(cmd="prefill", ids=ids[:a.start])
        nll, top1 = 0.0, 0
        for i in range(a.start, end):
            ask(cmd="logits", k=1, dump="row")
            z = np.fromfile(os.path.join(tmp, "row"), np.float32).astype(np.float64)
            m = z.max()
            nll += m + np.log(np.exp(z - m).sum()) - z[ids[i]]
            top1 += int(z.argmax()) == ids[i]
            ask(cmd="prefill", ids=[ids[i]])
        p.stdin.close()
    n = end - a.start
    print(json.dumps({"kind": "glimmer-ppl", "model": os.path.basename(info["model"].rstrip("/")), "scored": n, "start": a.start,
                      "perplexity": round(float(np.exp(nll / n)), 4), "top1": round(top1 / n, 4)}))


if __name__ == "__main__":
    main()
