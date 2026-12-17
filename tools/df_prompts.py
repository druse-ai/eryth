#!/usr/bin/env python3
"""Raw-continuation prompts for speculative-decoding acceptance, cut from the canonical prompt set's pinned streams.

The canonical prompts (tools/prompts.py, eryth-prompts-v1) are chat prompts that open a thinking block, so the
generated text is the model's reasoning. Draft acceptance depends strongly on what is generated, so DFlash/MTP runs
also measure two plain continuations of the same pinned sources, with no chat template:
  code_<L>.txt   the first L - 256 tokens of the code stream (CPython 3.13.1 files): the model continues Python code
  prose_<L>.txt  the first L - 256 tokens of the prose stream (PG-19 books): the model continues a novel
Each file is a prefix of the stream's own tokenization (token ids, space separated), so it depends only on the
pinned sources and tokenizer in tools/prompt_set/sources.json. The sha256 of every file is printed and checked
against tools/prompt_set/df_manifest.json when that file exists (--write-manifest creates it).

usage: df_prompts.py [--out DIR] [--cache DIR] [--lengths 2048,16384,65536] [--write-manifest]
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts  # noqa: E402

DF_MANIFEST = os.path.join(prompts.SET_DIR, "df_manifest.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--cache")
    ap.add_argument("--lengths", default="2048,16384,65536")
    ap.add_argument("--write-manifest", action="store_true")
    a = ap.parse_args()
    src = prompts.load_json(prompts.SOURCES)
    cache = a.cache or prompts.default_cache()
    out = a.out or prompts.default_out(src) + "-df"
    prompts.fetch(src, cache, only={"tokenizer.json", "prose", "code"}, quiet=True)
    tok = prompts.Tok(prompts.tok_file(src, cache, "tokenizer.json"))
    prose, code = prompts.streams(src, cache)
    margin = src["layout"]["margin"]
    os.makedirs(out, exist_ok=True)
    rows = []
    for kind, text in (("code", code), ("prose", prose)):
        ids = tok.encode(text)
        for L in (int(x) for x in a.lengths.split(",")):
            n = L - margin
            if n > len(ids):
                sys.exit(f"the {kind} stream has {len(ids)} tokens, fewer than {n}")
            data = (" ".join(map(str, ids[:n])) + "\n").encode()
            fn = f"{kind}_{L}.txt"
            with open(os.path.join(out, fn), "wb") as f:
                f.write(data)
            rows.append({"file": fn, "kind": kind, "length": L, "tokens": n, "sha256": hashlib.sha256(data).hexdigest()})
            print(f"{fn}: {n} tokens, sha256 {rows[-1]['sha256'][:16]}", file=sys.stderr)
    man = {"set": src["set"] + "-df", "sources_sha256": prompts.sha256_file(prompts.SOURCES),
           "built_with": {"tokenizers": tok.version}, "files": rows}
    if a.write_manifest:
        with open(DF_MANIFEST, "w") as f:
            json.dump(man, f, indent=1)
            f.write("\n")
        print(f"wrote {DF_MANIFEST}", file=sys.stderr)
    elif os.path.exists(DF_MANIFEST):
        old = {r["file"]: r["sha256"] for r in prompts.load_json(DF_MANIFEST)["files"]}
        bad = [r["file"] for r in rows if r["file"] in old and old[r["file"]] != r["sha256"]]
        if bad:
            sys.exit(f"these files differ from {DF_MANIFEST}: {bad}; do not benchmark with them")
        print(f"{out}: matches {DF_MANIFEST}", file=sys.stderr)
    print(out)


if __name__ == "__main__":
    main()
