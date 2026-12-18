#!/usr/bin/env python3
"""Make chat-templated prompt ids of ~DEPTH tokens without mlx-vlm (needs only the `tokenizers` package).

For ad-hoc tests only. Benchmarks use the canonical prompt set (tools/prompts.py); tools/bench.sh refuses id files
from this tool unless ALLOW_UNPINNED=1.

  mkids.py --model SNAPSHOT_DIR --depth 2048 --out ids_2048.txt TEXT_FILE...

The user message asks for an explanation of the given source text; the prompt ends with the generation prefix
'<|im_start|>assistant\\n<think>' (thinking on), like tools/ref.py mkids.
"""
import argparse
import os

from tokenizers import Tokenizer

ASK = "Read the following source and explain, step by step, what it does.\n\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-repeat", action="store_true", help="repeat the sources when they are too short")
    ap.add_argument("text", nargs="+")
    a = ap.parse_args()
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    if not hasattr(tok, "encode"):  # tokenizers 1.x encodes with compile()
        tok = tok.compile()
    text = ""
    for f in a.text:
        text += f"\n# file: {os.path.basename(f)}\n" + open(f, errors="replace").read()
    if not a.allow_repeat and len(tok.encode(text, add_special_tokens=False).ids) < a.depth:
        raise SystemExit(f"the sources are shorter than {a.depth} tokens: give more text, or --allow-repeat")
    while len(text) < a.depth * 6:  # --allow-repeat: repeat the sources if they are too short
        text += text

    def enc(body):
        s = "<|im_start|>user\n" + ASK + body + "<|im_end|>\n<|im_start|>assistant\n<think>"
        return tok.encode(s, add_special_tokens=False).ids

    lo, hi = 0, len(text)
    while hi - lo > 16:
        mid = (lo + hi) // 2
        if len(enc(text[:mid])) < a.depth:
            lo = mid
        else:
            hi = mid
    ids = enc(text[:lo])
    open(a.out, "w").write(" ".join(map(str, ids)) + "\n")
    print(f"{len(ids)} tokens -> {a.out}")


if __name__ == "__main__":
    main()
