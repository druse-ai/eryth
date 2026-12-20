#!/usr/bin/env python3
"""The canonical benchmark prompts (eryth-prompts-v1: tools/prompt_set/sources.json) for Muse Glimmer 1.5.

Same pinned sources, same user message (the request, 75% books, 25% CPython source, cut at token boundaries so the
prompt has exactly length - 256 tokens) as tools/prompts.py builds for Qwen4, but tokenized with Muse Glimmer's
tokenizer.json and wrapped in its chat_template.jinja: no system message, reasoning_effort at the template's default
(xhigh), current_date pinned (the template would read the clock), generation prompt `<|start|>assistant`.

  glimmer_prompts.py build --model DIR [--out DIR] [--lengths 2048,16384,...] [--cache DIR]

Writes ids_L.txt and prompt_L.txt per length and glimmer_manifest.json (SHA-256 of every file, of the tokenizer and
of the template) into --out. Needs `tokenizers` and `jinja2`.
"""
import argparse
import json
import os
import sys

import prompts as P

CURRENT_DATE = "2026-12-18"


def template_parts(model):
    """the rendered chat template around one user message: (before, after); the message itself goes in esc()'d"""
    import jinja2
    src = open(os.path.join(model, "chat_template.jinja")).read()
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    class Gen(jinja2.ext.Extension):  # transformers' {% generation %} block: renders its body
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return jinja2.nodes.Scope(body, lineno=lineno)

    env.add_extension(Gen)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    t = env.from_string(src)
    tc = json.load(open(os.path.join(model, "tokenizer_config.json")))
    bos = tc.get("bos_token")
    bos = bos["content"] if isinstance(bos, dict) else bos
    mark = "\x00USER\x00"
    text = t.render(messages=[{"role": "user", "content": mark}], add_generation_prompt=True, bos_token=bos,
                    current_date=CURRENT_DATE)
    before, after = text.split(mark)
    return before, after


def esc(s):  # the template's esc() macro on message content
    return s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--model", required=True, help="Muse Glimmer snapshot dir (tokenizer.json, chat_template.jinja)")
    ap.add_argument("--out", default="glimmer-prompts")
    ap.add_argument("--cache")
    ap.add_argument("--lengths", default="2048,8192,16384,32768")
    a = ap.parse_args()
    src = P.load_json(P.SOURCES)
    cache = a.cache or P.default_cache()
    P.fetch(src, cache, only={"prose", "code"})
    lay = dict(src["layout"])
    before, after = template_parts(a.model)
    P.render = lambda lay_, prose, code: (lambda u: (u, before + esc(u) + after))(
        lay_["user"].format(ask=lay_["ask"], prose_heading=lay_["prose_heading"], prose=prose,
                            code_heading=lay_["code_heading"], code=code))
    tpath = os.path.join(a.model, "tokenizer.json")
    tok = P.Tok(tpath)
    prose, code = P.streams(src, cache)
    pids = tok.encode(prose)
    pids = (pids, tok.byte_ends(pids))
    cids = tok.encode(code)
    cids = (cids, tok.byte_ends(cids))
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for L in [int(x) for x in a.lengths.split(",")]:
        user, text, ids, kp, kc = P.build_one(tok, lay, prose, pids, code, cids, L - lay["margin"])
        if tok.decode(ids) != text:
            sys.exit(f"length {L}: decoding the ids does not give the prompt text back")
        row = {"length": L, "tokens": len(ids), "prose_cut_tokens": kp, "code_cut_tokens": kc}
        for kind, fn, data in (("ids", f"ids_{L}.txt", (" ".join(map(str, ids)) + "\n").encode()),
                               ("prompt", f"prompt_{L}.txt", text.encode())):
            with open(os.path.join(a.out, fn), "wb") as f:
                f.write(data)
            row[kind] = {"file": fn, "bytes": len(data), "sha256": P.sha256_bytes(data)}
        rows.append(row)
        print(f"{L:>9}: {len(ids):,} tokens, ids sha256 {row['ids']['sha256'][:16]}", file=sys.stderr)
    man = {"set": src["set"] + " (Muse Glimmer 1.5 tokenizer and chat template)",
           "sources_sha256": P.sha256_file(P.SOURCES),
           "tokenizer_sha256": P.sha256_file(tpath),
           "chat_template_sha256": P.sha256_file(os.path.join(a.model, "chat_template.jinja")),
           "current_date": CURRENT_DATE, "built_with": {"tokenizers": tok.version}, "lengths": rows}
    with open(os.path.join(a.out, "glimmer_manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
