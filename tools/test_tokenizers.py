#!/usr/bin/env python3
"""The tools that use the Python `tokenizers` package work with both its 0.x API (Tokenizer.encode) and 1.x (no
Tokenizer.encode; Tokenizer.compile() returns the object that encodes), and give the same ids with each.

  python3 tools/test_tokenizers.py        (needs uv: each version runs in `uv run --with tokenizers==V`)

Runs tools/mkids.py, tools/tok_agree.py, tools/bench/race_client.py's tokenizer helpers and the re-encode snippet of
tools/bench/{comp,fair}_driver.sh on a small byte-level BPE tokenizer.json written here, so no model files are needed.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERSIONS = ["0.23.3", "1.0.0"]   # 0.23.3 = server/requirements.txt; 1.0.0 = the first release without encode
IM_START, IM_END = 256, 257


def read(path, mode="r"):
    with open(path, mode) as f:
        return f.read()


def byte_chars():
    """GPT-2's byte-to-unicode map: the 256 vocabulary strings of a byte-level BPE, in byte order."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for _, c in sorted(zip(bs, cs))]


def tokenizer_json():
    special = [{"id": i, "content": s, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
                "special": True} for i, s in ((IM_START, "<|im_start|>"), (IM_END, "<|im_end|>"))]
    bl = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": True}
    return {"version": "1.0", "truncation": None, "padding": None, "added_tokens": special, "normalizer": None,
            "pre_tokenizer": bl, "post_processor": None, "decoder": bl,
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                      "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                      "vocab": {c: i for i, c in enumerate(byte_chars())}, "merges": []}}


def driver_snippets():
    out = []
    for name in ("comp_driver.sh", "fair_driver.sh"):
        src = read(os.path.join(ROOT, "tools", "bench", name))
        found = re.findall(r"\"\$PY\" -c '([^']*from tokenizers import[^']*)'", src)
        if not found:
            raise AssertionError(f"tools/bench/{name}: no tokenizers snippet found")
        out += [(name, s) for s in found]
    return out


class Tokenizers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.uv = shutil.which("uv")
        if not cls.uv:
            raise AssertionError("tools/test_tokenizers.py needs uv on PATH")   # fail, never skip
        cls.tmp = tempfile.mkdtemp(prefix="tokenizers-test-")
        cls.model = os.path.join(cls.tmp, "model")
        os.makedirs(cls.model)
        with open(os.path.join(cls.model, "tokenizer.json"), "w") as f:
            json.dump(tokenizer_json(), f)
        cls.src = os.path.join(cls.tmp, "src.txt")
        with open(cls.src, "w") as f:
            f.write("def f(x):\n    return x * 2  # double it, ünïcödé too\n" * 40)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def py(self, version, *args):
        r = subprocess.run([self.uv, "run", "-q", "--no-project", "--with", f"tokenizers=={version}", "python", *args],
                           cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"tokenizers {version}: {' '.join(args)[:200]}\n{r.stdout}{r.stderr}")
        return r.stdout

    def test_version(self):
        for v in VERSIONS:
            self.assertEqual(self.py(v, "-c", "import tokenizers; print(tokenizers.__version__)").strip(), v)

    def test_mkids(self):
        got = {}
        for v in VERSIONS:
            out = os.path.join(self.tmp, f"ids_{v}.txt")
            self.py(v, "tools/mkids.py", "--model", self.model, "--depth", "200", "--out", out, self.src)
            got[v] = [int(x) for x in read(out).split()]
            ids = got[v]
            self.assertEqual(ids[0], IM_START, v)
            self.assertLessEqual(len(ids), 200, v)
            self.assertGreater(len(ids), 200 - 24, v)   # the binary search stops within 16 characters
            self.assertIn(IM_END, ids, v)
        self.assertEqual(got[VERSIONS[0]], got[VERSIONS[1]])

    def test_tok_agree(self):
        text = read(self.src)[:300]
        cand = os.path.join(self.tmp, "cand.text")
        with open(cand, "w") as f:
            f.write(text)
        ref = os.path.join(self.tmp, "ref.ids")
        with open(ref, "w") as f:   # byte-level, no merges: one id per byte, but the last one differs
            ids = list(text.encode("utf-8"))
            f.write(" ".join(map(str, ids[:-1] + [ids[-1] ^ 1])) + "\n")
        for v in VERSIONS:
            row = json.loads(self.py(v, "tools/tok_agree.py", ref, cand, "--n", "1000",
                                     "--tokenizer", os.path.join(self.model, "tokenizer.json")))
            self.assertEqual(row["identical_prefix"], len(ids) - 1, v)
            self.assertEqual(row["at_divergence"]["cand_text"], text[-1], v)

    def test_race_client(self):
        code = ("import sys; sys.path.insert(0, 'tools/bench'); import race_client as r; "
                "t = r.load_tokenizer(sys.argv[1]); s = 'hello <|im_end|> there'; "
                "ids = t.encode(s, add_special_tokens=False).ids; print(len(ids), r.matched_prefix(t, ids, s), r.matched_prefix(t, ids, 'help'))")
        for v in VERSIONS:
            n, full, part = map(int, self.py(v, "-c", code, os.path.join(self.model, "tokenizer.json")).split())
            self.assertEqual((n, full, part), (len("hello  there") + 1, n, 3), v)

    def test_driver_snippets(self):
        for name, snip in driver_snippets():
            for v in VERSIONS:
                out = os.path.join(self.tmp, "x.ids")
                printed = self.py(v, "-c", snip, os.path.join(self.model, "tokenizer.json"), self.src, out)
                self.assertIn("roundtrip ok", printed, f"{name}, tokenizers {v}")
                self.assertEqual(len(read(out).split()), len(read(self.src, "rb")), f"{name}, tokenizers {v}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
