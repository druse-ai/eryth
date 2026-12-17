#!/usr/bin/env python3
"""The canonical benchmark prompts: one public, pinned prompt set for every engine on every machine.

  prompts.py fetch  [--cache DIR]               download the pinned sources and tokenizer files, check SHA-256
  prompts.py build  [--out DIR] [--cache DIR]   build every length (fetches first), compare with manifest.json
  prompts.py verify [--out DIR] [--template] [--official] [--llama-tokenize BIN --gguf FILE]
  prompts.py lookup FILE...                     which pinned prompt is this file? one JSON line each; exit 3 if any
                                                file is not part of the set (stdlib only, used by tools/bench.sh)
  prompts.py path KIND LENGTH [--out DIR]       path of the ids, prompt or user file for a length (prints only)
  prompts.py build --write-manifest             maintainers: write tools/prompt_set/manifest.json from this build

The recipe is tools/prompt_set/sources.json: public-domain books from the PG-19 test split and CPython v3.13.1
standard-library modules, fetched from pinned URLs and checked by SHA-256, and the Qwen4 tokenizer from
Qwen/Qwen4-35B-A3B at a pinned revision. For each length L in the recipe the prompt has exactly L - 256 tokens:
the model's chat template with its default system line, one user message (a request, then the first 75% of the
body from the books and the last 25% from the source files, each cut from the start of its stream), and the
generation prefix with thinking on. A build writes, per length:

  ids_L.txt     token ids, space separated, one line: what eryth, mlx-vlm (tools/ref.py gen), llama-server
                (/completion with a token array) and the other id-taking servers read
  prompt_L.txt  the same prompt as text, control tokens written out; tokenizing it gives ids_L.txt exactly
  user_L.txt    the user message alone, for servers that only take chat messages and apply the template themselves

The build is deterministic. It stops if any source, tokenizer file or output differs from the pinned hashes, so a
built set is either exactly the published one or nothing. Needs `tokenizers` (build, verify); `jinja2` for verify
--template; `tiktoken` for verify --official. fetch, lookup and path need only the standard library.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS)
SET_DIR = os.path.join(TOOLS, "prompt_set")
SOURCES = os.path.join(SET_DIR, "sources.json")
MANIFEST = os.path.join(SET_DIR, "manifest.json")
# Qwen's reference tokenizer split pattern (tokenization_qwen4.py at the pinned revision); tokenizer.json uses the same
QWEN4_PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
             r"|\s*[\r\n]+|\s+(?!\S)|\s+")


def load_json(p):
    with open(p) as f:
        return json.load(f)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def default_out(src):
    return os.environ.get("PROMPTS_DIR") or os.path.join(ROOT, ".scratch", "prompts", src["set"])


def default_cache():
    return os.environ.get("PROMPTS_CACHE") or os.path.join(ROOT, ".scratch", "prompts", "cache")


def all_files(src):
    """Every pinned input: (kind, entry). The cache stores each one under its SHA-256."""
    out = [("tokenizer", f) for f in src["tokenizer"]["files"]]
    out += [("prose", d) for d in src["prose"]["docs"]] + [("code", d) for d in src["code"]["docs"]]
    return out


def cached(cache, entry):
    return os.path.join(cache, entry["sha256"])


def fetch(src, cache, only=None, quiet=False):
    os.makedirs(cache, exist_ok=True)
    for kind, e in all_files(src):
        if only and kind not in only and e.get("name") not in only:
            continue
        p = cached(cache, e)
        if os.path.exists(p) and sha256_file(p) == e["sha256"]:
            continue
        for attempt in range(3):
            try:
                req = urllib.request.Request(e["url"], headers={"User-Agent": "eryth-prompts/1"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except Exception as x:  # network hiccup: retry twice, then give up loudly
                if attempt == 2:
                    sys.exit(f"fetch failed: {e['url']}: {x}")
                time.sleep(2 + 4 * attempt)
        got = sha256_bytes(data)
        if got != e["sha256"] or len(data) != e["bytes"]:
            sys.exit(f"SHA-256 mismatch for {e['url']}: got {got} ({len(data)} bytes), pinned {e['sha256']} "
                     f"({e['bytes']} bytes). The source changed upstream; the set cannot be rebuilt from it.")
        fd, tmp = tempfile.mkstemp(dir=cache)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, p)
        if not quiet:
            print(f"fetched {e.get('name') or e.get('path') or e.get('id')}: {len(data):,} bytes, sha256 ok",
                  file=sys.stderr)


def normalize(text, prose):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if prose:
        text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def streams(src, cache):
    lay = src["layout"]
    docs = []
    for d in src["prose"]["docs"]:
        text = normalize(open(cached(cache, d), "rb").read().decode("utf-8"), True)
        docs.append(lay["prose_doc"].format(title=d["title"], year=d["year"], id=d["id"], text=text))
    prose = lay["doc_separator"].join(docs)
    docs = []
    for d in src["code"]["docs"]:
        text = normalize(open(cached(cache, d), "rb").read().decode("utf-8"), False)
        docs.append(lay["code_doc"].format(path=d["path"], text=text))
    code = lay["doc_separator"].join(docs)
    return prose, code


def tok_file(src, cache, name):
    e = next(f for f in src["tokenizer"]["files"] if f["name"] == name)
    return cached(cache, e)


def render(lay, prose, code):
    user = lay["user"].format(ask=lay["ask"], prose_heading=lay["prose_heading"], prose=prose,
                              code_heading=lay["code_heading"], code=code)
    return user, lay["template"].format(system=lay["system"], user=user)


class Tok:
    """The tokenizer.json through the `tokenizers` package: the 0.x API (Tokenizer.encode) or 1.x (compile())."""

    def __init__(self, path):
        import tokenizers
        t = tokenizers.Tokenizer.from_file(path)
        self.t = t.compile() if hasattr(t, "compile") else t
        self.version = tokenizers.__version__

    def encode(self, text):
        return list(self.t.encode(text, add_special_tokens=False).ids)

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=False)

    def byte_ends(self, ids):
        """Cumulative byte length of the text after each token."""
        out, n = [], 0
        for i in ids:
            # byte-level BPE: each character of a vocabulary string stands for one byte (GPT-2's byte-to-unicode map)
            n += len(self.t.id_to_token(i))
            out.append(n)
        return out


def build_one(tok, lay, prose, pids, code, cids, n_target):
    """Cut both streams at token boundaries so that the whole prompt has exactly n_target tokens."""
    def cut(text, ids, k):
        if k > len(ids[0]):
            return None
        raw = text.encode("utf-8")[:ids[1][k - 1] if k else 0]
        return raw.decode("utf-8")

    def cut_ok(text, ids, k):  # a token boundary inside a multi-byte character: move to the next boundary
        while True:
            try:
                return cut(text, ids, k), k
            except UnicodeDecodeError:
                k += 1

    _, empty = render(lay, "", "")
    overhead = len(tok.encode(empty))
    body = n_target - overhead
    code_part, kc = cut_ok(code, cids, round(body * lay["code_fraction"]))
    if code_part is None:
        sys.exit(f"the code sources are too short for {n_target} tokens")
    kp, tried = body - kc, {}
    for _ in range(64):  # the cut tokens can merge with the text around them: correct the prose cut until exact
        prose_part, kp = cut_ok(prose, pids, kp)
        if prose_part is None:
            sys.exit(f"the prose sources are too short for {n_target} tokens")
        user, text = render(lay, prose_part, code_part)
        ids = tok.encode(text)
        if len(ids) == n_target:
            return user, text, ids, kp, kc
        tried[kp] = len(ids)
        step = n_target - len(ids)
        nxt = kp + step
        while nxt in tried:  # oscillating around a merge: walk past it one token at a time
            nxt += 1 if step > 0 else -1
        kp = nxt
    sys.exit(f"could not hit exactly {n_target} tokens (tried prose cuts {sorted(tried)})")


def cmd_fetch(a):
    src = load_json(SOURCES)
    fetch(src, a.cache or default_cache())
    print("all pinned files present and verified", file=sys.stderr)


def files_ok(man, out):
    for ln in man["lengths"]:
        for kind in ("ids", "prompt", "user"):
            p = os.path.join(out, ln[kind]["file"])
            if not os.path.exists(p) or sha256_file(p) != ln[kind]["sha256"]:
                return False
    return True


def cmd_build(a):
    src = load_json(SOURCES)
    out, cache = a.out or default_out(src), a.cache or default_cache()
    man = load_json(MANIFEST) if os.path.exists(MANIFEST) else None
    if man and not a.write_manifest and man["sources_sha256"] == sha256_file(SOURCES) and files_ok(man, out):
        print(f"{out}: every file matches the manifest, nothing to build", file=sys.stderr)
        return
    fetch(src, cache, only={"tokenizer.json", "prose", "code"}, quiet=False)
    tok = Tok(tok_file(src, cache, "tokenizer.json"))
    tk_version = tok.version
    lay = src["layout"]
    prose, code = streams(src, cache)
    specials = [t["content"] for t in json.load(open(tok_file(src, cache, "tokenizer.json")))["added_tokens"]]
    for name, s in (("prose", prose), ("code", code)):
        bad = [t for t in specials if t in s]
        if bad:  # a control-token string in the data would be tokenized differently by different tokenizers
            sys.exit(f"the {name} sources contain control-token text {bad[:5]}")
    pids = tok.encode(prose)
    pids = (pids, tok.byte_ends(pids))
    cids = tok.encode(code)
    cids = (cids, tok.byte_ends(cids))
    for name, (ids_, ends) in (("prose", pids), ("code", cids)):
        if ends[-1] != len((prose if name == "prose" else code).encode("utf-8")):
            sys.exit(f"the {name} token byte lengths do not add up to the text: not a byte-level BPE tokenizer?")
    print(f"streams: prose {len(prose):,} chars {len(pids[0]):,} tokens, code {len(code):,} chars "
          f"{len(cids[0]):,} tokens", file=sys.stderr)
    os.makedirs(out, exist_ok=True)
    rows = []
    for L in lay["lengths"]:
        n = L - lay["margin"]
        user, text, ids, kp, kc = build_one(tok, lay, prose, pids, code, cids, n)
        if tok.decode(ids) != text:
            sys.exit(f"length {L}: decoding the ids does not give the prompt text back")
        files = {"ids": (f"ids_{L}.txt", (" ".join(map(str, ids)) + "\n").encode()),
                 "prompt": (f"prompt_{L}.txt", text.encode("utf-8")),
                 "user": (f"user_{L}.txt", user.encode("utf-8"))}
        row = {"length": L, "tokens": len(ids), "prose_cut_tokens": kp, "code_cut_tokens": kc}
        for kind, (fn, data) in files.items():
            with open(os.path.join(out, fn), "wb") as f:
                f.write(data)
            row[kind] = {"file": fn, "bytes": len(data), "sha256": sha256_bytes(data)}
        rows.append(row)
        print(f"{L:>9}: {len(ids):,} tokens, ids sha256 {row['ids']['sha256'][:16]}", file=sys.stderr)
    new = {"set": src["set"], "sources_sha256": sha256_file(SOURCES),
           "tokenizer": {"file": "tokenizer.json", "sha256": os.path.basename(tok_file(src, cache, "tokenizer.json")),
                         "repo": src["tokenizer"]["repo"], "revision": src["tokenizer"]["revision"]},
           "built_with": {"tokenizers": tk_version},
           "streams": {"prose_sha256": sha256_bytes(prose.encode()), "prose_tokens": len(pids[0]),
                       "code_sha256": sha256_bytes(code.encode()), "code_tokens": len(cids[0])},
           "lengths": rows}
    if a.write_manifest:
        with open(MANIFEST, "w") as f:
            json.dump(new, f, indent=1)
            f.write("\n")
        print(f"wrote {MANIFEST}", file=sys.stderr)
        return
    if not man:
        sys.exit(f"no {MANIFEST}: nothing to compare with (maintainers: --write-manifest)")
    strip = lambda m: {k: v for k, v in m.items() if k != "built_with"}
    if strip(new) != strip(man):
        diff = [r["length"] for r, s in zip(new["lengths"], man["lengths"]) if r != s]
        sys.exit(f"this build differs from {MANIFEST} (lengths {diff or 'none'}; sources or stream hashes "
                 f"otherwise). tokenizers {tk_version} here, {man['built_with']['tokenizers']} in the manifest. "
                 f"Do not benchmark with these files.")
    print(f"{out}: built, identical to the manifest", file=sys.stderr)


def cmd_verify(a):
    src = load_json(SOURCES)
    man = load_json(MANIFEST)
    out, cache = a.out or default_out(src), a.cache or default_cache()
    if not files_ok(man, out):
        sys.exit(f"{out}: files missing or not matching the manifest; run prompts.py build")
    fetch(src, cache, only={"tokenizer.json"} | ({"chat_template.jinja"} if a.template else set())
          | ({"tiktoken.model"} if a.official else set()), quiet=True)
    tok = Tok(tok_file(src, cache, "tokenizer.json"))
    lay = src["layout"]
    tmpl = enc = None
    if a.template:
        import jinja2
        import jinja2.ext
        import jinja2.sandbox

        class Generation(jinja2.ext.Extension):  # transformers' {% generation %} tag; renders its body unchanged
            tags = {"generation"}

            def parse(self, parser):
                lineno = next(parser.stream).lineno
                body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
                return jinja2.nodes.Scope(body, lineno=lineno)

        def raise_exception(msg):
            raise ValueError(msg)
        env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                           extensions=[Generation, jinja2.ext.loopcontrols])
        env.globals["raise_exception"] = raise_exception
        tmpl = env.from_string(open(tok_file(src, cache, "chat_template.jinja")).read())
    if a.official:
        import base64
        import tiktoken
        ranks = {}
        for line in open(tok_file(src, cache, "tiktoken.model"), "rb"):
            if line.strip():
                b, r = line.split()
                ranks[base64.b64decode(b)] = int(r)
        added = {t["content"]: t["id"] for t in json.load(open(tok_file(src, cache, "tokenizer.json")))["added_tokens"]}
        enc = tiktoken.Encoding(name="qwen4", pat_str=QWEN4_PAT, mergeable_ranks=ranks, special_tokens=added)
    fails = 0
    for ln in man["lengths"]:
        L = ln["length"]
        ids = [int(x) for x in open(os.path.join(out, ln["ids"]["file"])).read().split()]
        text = open(os.path.join(out, ln["prompt"]["file"]), encoding="utf-8").read()
        user = open(os.path.join(out, ln["user"]["file"]), encoding="utf-8").read()
        checks = {"count": len(ids) == ln["tokens"] == L - lay["margin"],
                  "text->ids": tok.encode(text) == ids,
                  "ids->text": tok.decode(ids) == text,
                  "user->prompt": render_user(lay, user) == text}
        if tmpl:
            checks["chat_template"] = tmpl.render(messages=[{"role": "user", "content": user}],
                                                  add_generation_prompt=True) == text
        if enc:
            # Qwen's encoder: control scaffolding with special tokens allowed, message text with none allowed
            sp = lambda s: enc.encode(s, allowed_special="all")
            dt = lambda s: enc.encode(s, disallowed_special=())
            ref = (sp("<|im_start|>system\n") + dt(lay["system"]) + sp("<|im_end|>\n") + sp("<|im_start|>user\n")
                   + dt(user) + sp("<|im_end|>\n") + sp("<|im_start|>assistant\n") + sp("<think>"))
            checks["official_tokenizer"] = ref == ids
        if a.llama_tokenize:
            checks["llama_tokenize"] = llama_ids(a.llama_tokenize, a.gguf, os.path.join(out, ln["prompt"]["file"])) == ids
        bad = [k for k, v in checks.items() if not v]
        fails += bool(bad)
        print(json.dumps({"length": L, "tokens": len(ids), **checks}))
    if fails:
        sys.exit(f"{fails} length(s) failed a check")
    print("all checks passed", file=sys.stderr)


def render_user(lay, user):
    return lay["template"].format(system=lay["system"], user=user)


def llama_ids(binary, gguf, path):
    """llama.cpp's own tokenizer on the prompt text (control tokens parsed, no BOS added)."""
    p = subprocess.run([binary, "-m", gguf, "-f", path, "--ids", "--no-bos", "--log-disable"],
                       capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"llama-tokenize failed: {p.stderr[-1000:]}")
    m = re.search(r"\[([\d,\s]*)\]\s*$", p.stdout)
    return [int(x) for x in m.group(1).replace(",", " ").split()] if m else None


def cmd_lookup(a):
    man = load_json(MANIFEST)
    by_hash = {}
    for ln in man["lengths"]:
        for kind in ("ids", "prompt", "user"):
            by_hash[ln[kind]["sha256"]] = (kind, ln)
    unpinned = 0
    for p in a.files:
        h = sha256_file(p) if os.path.exists(p) else None
        hit = by_hash.get(h)
        row = {"file": os.path.basename(p), "sha256": h, "pinned": bool(hit)}
        if hit:
            kind, ln = hit
            row.update({"set": man["set"], "kind": kind, "length": ln["length"], "tokens": ln["tokens"],
                        "ids_sha256": ln["ids"]["sha256"]})
        unpinned += not hit
        print(json.dumps(row))
    sys.exit(3 if unpinned else 0)


def cmd_path(a):
    src = load_json(SOURCES)
    if a.length not in src["layout"]["lengths"]:
        sys.exit(f"{a.length} is not a length of the set: {src['layout']['lengths']}")
    print(os.path.join(a.out or default_out(src), f"{a.kind}_{a.length}.txt"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("--cache")
    p = sub.add_parser("build")
    p.add_argument("--out")
    p.add_argument("--cache")
    p.add_argument("--write-manifest", action="store_true")
    p = sub.add_parser("verify")
    p.add_argument("--out")
    p.add_argument("--cache")
    p.add_argument("--template", action="store_true", help="render the pinned chat_template.jinja (needs jinja2)")
    p.add_argument("--official", action="store_true", help="Qwen's reference tiktoken tokenizer (needs tiktoken)")
    p.add_argument("--llama-tokenize", help="llama.cpp's llama-tokenize binary, with --gguf")
    p.add_argument("--gguf")
    p = sub.add_parser("lookup")
    p.add_argument("files", nargs="+")
    p = sub.add_parser("path")
    p.add_argument("kind", choices=["ids", "prompt", "user"])
    p.add_argument("length", type=int)
    p.add_argument("--out")
    a = ap.parse_args()
    {"fetch": cmd_fetch, "build": cmd_build, "verify": cmd_verify, "lookup": cmd_lookup, "path": cmd_path}[a.cmd](a)


if __name__ == "__main__":
    main()
