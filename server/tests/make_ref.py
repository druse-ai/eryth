#!/usr/bin/env python3
"""Reference renderings for test_template.py, made with transformers itself (not by our code).

    python make_ref.py <model snapshot dir> > ref.json                          # Qwen4, cases.py
    python make_ref.py <Glimmer snapshot dir> cases_glimmer > ref_glimmer.json  # Muse Glimmer, cases_glimmer.py

Needs a venv with transformers (only the tokenizer is loaded, no weights, no GPU). For every case in cases.py:
apply_chat_template(..., tokenize=False) text and tokenize=True ids, add_generation_prompt=True. Tool-call
arguments are JSON-decoded first, as the server does (the template reads them only as dicts).
"""
import hashlib
import json
import sys
from pathlib import Path

import transformers
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
import importlib  # noqa: E402


def decode_args(messages):
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}}
                               for c in m["tool_calls"]]
        out.append(m)
    return out


def main():
    d = Path(sys.argv[1])
    CASES = importlib.import_module(sys.argv[2] if len(sys.argv) > 2 else "cases").CASES
    tok = AutoTokenizer.from_pretrained(str(d))
    ref = {"transformers": transformers.__version__,
           "template_sha256": hashlib.sha256((d / "chat_template.jinja").read_bytes()).hexdigest(), "cases": {}}
    for c in CASES:
        msgs = decode_args(c["messages"])
        kw = dict(tools=c["tools"], add_generation_prompt=True, **c["kwargs"])
        text = tok.apply_chat_template(msgs, tokenize=False, **kw)
        ids = tok.apply_chat_template(msgs, tokenize=True, **kw)
        if isinstance(ids, dict) or hasattr(ids, "keys"):  # transformers 5 returns a BatchEncoding
            ids = ids["input_ids"]
        ref["cases"][c["name"]] = {"text": text, "ids": list(ids)}
    json.dump(ref, sys.stdout, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
