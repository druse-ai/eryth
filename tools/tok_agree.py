#!/usr/bin/env python3
"""Divergence of generated outputs from a reference greedy output (fast mode quality, docs/design.md).

  tok_agree.py REF CAND [CAND ...] [--n 256] [--tokenizer tokenizer.json] [--labels a,b,...]
REF and each CAND are token-id files (whitespace or comma separated, as eryth --out writes). A CAND ending in .text
is engine text and is encoded with --tokenizer (needs `tokenizers`) without special tokens.
Per CAND one JSON row: identical prefix (= index of the first divergence, n when none in the first n), positional
agreement over the first n tokens (how many i < n have cand[i] == ref[i]), and the diverging tokens.
"""
import argparse, json, os


def read(path, tok):
    s = open(path).read()
    if path.endswith(".text"):
        if tok is None:
            raise SystemExit(f"{path}: text output needs --tokenizer")
        return tok.encode(s, add_special_tokens=False).ids
    return [int(x) for x in s.replace(",", " ").split()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref"); ap.add_argument("cand", nargs="+")
    ap.add_argument("--n", type=int, default=256); ap.add_argument("--tokenizer"); ap.add_argument("--labels", default="")
    a = ap.parse_args()
    tok = None
    if a.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
        if not hasattr(tok, "encode"):  # tokenizers 1.x encodes with compile()
            tok = tok.compile()
    ref = read(a.ref, tok)
    labels = a.labels.split(",") if a.labels else [os.path.basename(c) for c in a.cand]
    for lab, c in zip(labels, a.cand):
        x = read(c, tok)
        n = min(a.n, len(ref), len(x))
        div = next((i for i in range(n) if x[i] != ref[i]), n)
        row = {"kind": "tok-agree", "label": lab, "ref": a.ref, "cand": c, "n": n, "ref_tokens": len(ref),
               "cand_tokens": len(x), "identical_prefix": div, "first_divergence": None if div == n else div,
               "positional_agree": sum(x[i] == ref[i] for i in range(n))}
        if div < n:
            row["at_divergence"] = {"ref": ref[div], "cand": x[div]}
            if tok is not None:
                row["at_divergence"].update({"ref_text": tok.decode(ref[div:div + 4]), "cand_text": tok.decode(x[div:div + 4])})
        print(json.dumps(row))


if __name__ == "__main__":
    main()
