#!/usr/bin/env python3
"""The tools that use the Python `tokenizers` package work with both its 0.x API (Tokenizer.encode) and 1.x (no
Tokenizer.encode; Tokenizer.compile() returns the object that encodes), and give the same ids with each.

  python3 tools/test_tokenizers.py        (needs uv; QWEN_TOKENIZER=require turns the Qwen skip into a failure)

Each version is installed with hashes (`uv pip install --require-hashes`) into its own venv: 0.23.3 from
server/requirements.txt, 1.0.0 from tools/ci/tokenizers-1.txt. `uv run --with-requirements` does not check hashes.

Runs tools/mkids.py, tools/tok_agree.py, tools/bench/race_client.py (its main(), against a fake streaming server), the
prompt-id script in tools/mode_sweep.sh and the re-encode snippet of tools/bench/{comp,fair}_driver.sh on a made-up
tokenizer.json written here: byte-level BPE with trained merges, Qwen's split regex, an NFC normalizer and added
tokens, so no model files are needed. When server/setup.sh has fetched the real Qwen tokenizer.json into
server/.scratch/model, ids on it are compared too.
"""
import collections
import faulthandler
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# version -> its hashed requirements file. 0.23.3 = server/requirements.txt; 1.0.0 = the first release without encode.
# Bounds, so a hang fails with output instead of running into the CI job's limit: one tool run, one uv step, and one
# test (setUpClass counts as one), after which faulthandler prints every thread's stack and exits.
RUN_TIMEOUT, UV_TIMEOUT, TEST_TIMEOUT = 120, 300, 600
VERSIONS = {"0.23.3": "server/requirements.txt", "1.0.0": "tools/ci/tokenizers-1.txt"}
QWEN = os.path.join(ROOT, "server", ".scratch", "model", "tokenizer.json")
QWEN_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
              r"|\s*[\r\n]+|\s+(?!\S)|\s+")   # Qwen4's pre-tokenizer split, as in its tokenizer.json
SRC = "def f(x):\n    return x * 2  # double it, ünïcödé too\n"
CORPUS = SRC * 4 + ("The tokenizer reads the text and returns the token ids. Don't return the wrong ids; "
                    "it's the reference that they'll compare against.\n") * 3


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


def train_merges(corpus, n):
    """Plain BPE training on CORPUS split roughly like QWEN_SPLIT (Python's re has no \\p{L}). The first merge is
    "1"+"2", which the split must keep from applying: it isolates every digit."""
    bc = byte_chars()
    words = re.findall(r"'(?:s|t|re|ve|m|ll|d)|[^\r\n\w]?[^\W\d_]+|\d| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                       corpus)
    seqs = collections.Counter(tuple(bc[b] for b in w.encode("utf-8")) for w in words)
    merges = [("1", "2")]
    while len(merges) < n:
        pairs = collections.Counter()
        for s, c in seqs.items():
            for p in zip(s, s[1:]):
                pairs[p] += c
        if not pairs:
            break
        (a, b), c = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
        if c < 2:
            break
        merges.append((a, b))
        merged = collections.Counter()
        for s, c in seqs.items():
            out, i = [], 0
            while i < len(s):
                if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            merged[tuple(out)] += c
        seqs = merged
    return merges


def tokenizer_json():
    """A small tokenizer.json shaped like Qwen4's (BPE with ignore_merges, split regex then ByteLevel), plus an NFC
    normalizer, which Qwen4 has none of."""
    vocab = {c: i for i, c in enumerate(byte_chars())}
    merges = train_merges(CORPUS, 160)
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    added = [{"id": len(vocab) + k, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
              "normalized": False, "special": special}
             for k, (s, special) in enumerate((("<|im_start|>", True), ("<|im_end|>", True),
                                               ("<think>", False), ("</think>", False)))]
    bl = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    return {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": QWEN_SPLIT}, "behavior": "Isolated", "invert": False}, bl]},
            "post_processor": bl, "decoder": bl,
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                      "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                      "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}}


FIXTURE = tokenizer_json()
N_MODEL = len(FIXTURE["model"]["vocab"])
IM_START, IM_END, THINK, THINK_END = (t["id"] for t in FIXTURE["added_tokens"])

# Encodes each text of a JSON list through race_client.load_tokenizer, the same shim the other tools inline.
ENCODE = """import json, sys
sys.path.insert(0, "tools/bench")
import race_client
t = race_client.load_tokenizer(sys.argv[1])
rows = []
for s in json.load(open(sys.argv[2])):
    ids = t.encode(s, add_special_tokens=False).ids
    rows.append({"ids": ids, "text": t.decode(ids, skip_special_tokens=False),
                 "last": t.decode(ids[-1:], skip_special_tokens=False)})
print(json.dumps(rows))
"""

# An OpenAI /v1/completions stand-in for race_client.py: answers /health, streams a fixed text with no usage block,
# so race_client re-encodes the text to count tokens and decodes the reference ids to match them.
FAKE_SERVER = """import json, socketserver, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
TEXT = json.load(open(sys.argv[2]))
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.send_header("Content-Length", "0")
        self.end_headers()
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(0, len(TEXT), 5):
            self.wfile.write(b"data: " + json.dumps({"choices": [{"text": TEXT[i:i + 5]}]}).encode() + b"\\n\\n")
        self.wfile.write(b"data: [DONE]\\n\\n")
class Server(ThreadingHTTPServer):
    def server_bind(self):   # HTTPServer's also calls socket.getfqdn, a reverse DNS lookup that can stall for minutes
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]
srv = Server(("127.0.0.1", int(sys.argv[1])), H)
print(f"fake server: listening on {srv.server_address}", file=sys.stderr, flush=True)
srv.serve_forever()
"""

FIXTURE_TEXTS = [
    "def f(x):\n    return x * 2",        # 0: merges
    "caf\u00e9 na\u00efve", "cafe\u0301 nai\u0308ve",   # 1, 2: NFC and NFD spellings, one id sequence
    "1212",                               # 3: digits split one by one although "12" is a merge
    "x<think>y</think>z",                 # 4: added tokens next to text, no spaces
    "x", "y", "z",                        # 5-7
    "<|im_start|>user\nDon't stop<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "it's  two   spaces\n\n\ttab and trailing   ",
    "emoji 🙂 and 中文 and ünïcödé",
]
QWEN_TEXTS = [
    "<|im_start|>user\nExplain this function.<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "def f(x):\n    return x * 2  # double it\n",
    "Numbers 1234567 and 3.14159, contractions they'll and it's.",
    "emoji 🙂, 中文分词, ünïcödé, Ελληνικά",
    "   leading spaces, a\ttab\r\nCRLF and trailing   ",
    "x<think>y</think>z<|im_end|>",
]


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
        faulthandler.dump_traceback_later(TEST_TIMEOUT, exit=True)
        cls.addClassCleanup(faulthandler.cancel_dump_traceback_later)
        cls.uv = shutil.which("uv")
        if not cls.uv:
            raise AssertionError("tools/test_tokenizers.py needs uv on PATH")   # fail, never skip
        cls.tmp = tempfile.mkdtemp(prefix="tokenizers-test-")
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)   # also when setUpClass fails
        cls.python = {}
        for v, req in VERSIONS.items():
            venv = os.path.join(cls.tmp, f"venv-{v}")
            for cmd in ([cls.uv, "venv", "-q", "--python", "3.12", venv],
                        [cls.uv, "pip", "install", "-q", "--python", os.path.join(venv, "bin", "python"),
                         "--require-hashes", "-r", os.path.join(ROOT, req)]):
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=UV_TIMEOUT)
                if r.returncode:
                    raise AssertionError(f"tokenizers {v}: {' '.join(cmd)}\n{r.stdout}{r.stderr}")
            cls.python[v] = os.path.join(venv, "bin", "python")
        cls.model = os.path.join(cls.tmp, "model")
        os.makedirs(cls.model)
        cls.tok = os.path.join(cls.model, "tokenizer.json")
        with open(cls.tok, "w") as f:
            json.dump(FIXTURE, f)
        cls.src = os.path.join(cls.tmp, "src.txt")
        with open(cls.src, "w") as f:
            f.write(SRC * 40)

    def setUp(self):
        faulthandler.dump_traceback_later(TEST_TIMEOUT, exit=True)   # replaces setUpClass's timer
        self.addCleanup(faulthandler.cancel_dump_traceback_later)

    def py(self, version, *args, log=None):
        """Runs a tool under one tokenizers version; on failure shows its output and, if given, the log it wrote."""
        try:
            r = subprocess.run([self.python[version], *args], cwd=ROOT, capture_output=True, text=True,
                               timeout=RUN_TIMEOUT)
            code, out, err = r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired as e:
            text = lambda x: x.decode(errors="replace") if isinstance(x, bytes) else x or ""   # bytes despite text=True
            code, out, err = f"timeout after {RUN_TIMEOUT} s", text(e.stdout), text(e.stderr)
        if code != 0:
            shown = f"\n--- {log}:\n{read(log) if os.path.exists(log) else '(not written)'}" if log else ""
            self.fail(f"tokenizers {version}: exit {code}: {' '.join(args)[:200]}\n{out}{err}{shown}")
        return out

    def encode(self, tokenizer, texts):
        """{version: [{ids, text, last}, ...]}, checked equal across versions."""
        path = os.path.join(self.tmp, "texts.json")
        with open(path, "w") as f:
            json.dump(texts, f)
        got = {v: json.loads(self.py(v, "-c", ENCODE, tokenizer, path)) for v in VERSIONS}
        first, *rest = VERSIONS
        for v in rest:
            for i, s in enumerate(texts):
                self.assertEqual(got[v][i], got[first][i], f"{s!r}: tokenizers {v} vs {first}")
        return got[first]

    def test_version(self):
        for v in VERSIONS:
            self.assertEqual(self.py(v, "-c", "import tokenizers; print(tokenizers.__version__)").strip(), v)

    def test_fixture_exercises_the_tokenizer(self):
        """The made-up tokenizer.json uses merges, the split regex, the normalizer and added tokens, so a difference
        in any of them between versions shows up as different ids."""
        e = [r["ids"] for r in self.encode(self.tok, FIXTURE_TEXTS)]
        self.assertTrue(any(256 <= i < N_MODEL for i in e[0]), f"no merged token in {e[0]}")
        self.assertLess(len(e[0]), len(FIXTURE_TEXTS[0].encode()))
        self.assertEqual(e[1], e[2], "NFC and NFD spellings must normalize to the same ids")
        self.assertEqual(len(e[3]), 4, f"the split regex must isolate each digit: {e[3]}")
        self.assertEqual(e[4], e[5] + [THINK] + e[6] + [THINK_END] + e[7])
        self.assertEqual((e[8][0], e[8].count(IM_START), e[8].count(IM_END), e[8][-2]), (IM_START, 2, 1, THINK))

    def test_qwen_tokenizer(self):
        if not os.path.exists(QWEN):
            if os.environ.get("QWEN_TOKENIZER") == "require":
                self.fail(f"{QWEN} missing; run server/setup.sh --no-test")
            self.skipTest(f"{os.path.relpath(QWEN, ROOT)} absent (server/setup.sh --no-test fetches it): "
                          "ids on the real Qwen tokenizer not compared")
        for s, r in zip(QWEN_TEXTS, self.encode(QWEN, QWEN_TEXTS)):
            self.assertEqual(r["text"], s, "decode(encode(s)) == s")
            self.assertLess(len(r["ids"]), len(s.encode()), s)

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
            self.assertEqual(ids[-1], THINK, v)   # the prompt ends with the added token <think>
        self.assertEqual(*got.values())

    def test_tok_agree(self):
        text = SRC * 3
        cand = os.path.join(self.tmp, "cand.text")
        with open(cand, "w") as f:
            f.write(text)
        enc = self.encode(self.tok, [text])[0]
        ids = enc["ids"]
        ref = os.path.join(self.tmp, "ref.ids")
        with open(ref, "w") as f:   # the text's own ids, but the last one differs
            f.write(" ".join(map(str, ids[:-1] + [IM_END])) + "\n")
        for v in VERSIONS:
            row = json.loads(self.py(v, "tools/tok_agree.py", ref, cand, "--n", "1000", "--tokenizer", self.tok))
            self.assertEqual(row["identical_prefix"], len(ids) - 1, v)
            self.assertEqual(row["at_divergence"]["cand_text"], enc["last"], v)

    def test_fake_server_skips_reverse_dns(self):
        """The fake server listens without a reverse DNS lookup. HTTPServer.server_bind calls socket.getfqdn between
        bind and listen. Where that lookup stalls (macOS CI runners), the bound socket is not yet listening, so
        race_client's /health probes time out and it reports "server did not come up". Here the lookup hangs."""
        server, text = os.path.join(self.tmp, "server.py"), os.path.join(self.tmp, "text.json")
        with open(server, "w") as f:
            f.write(FAKE_SERVER)
        with open(text, "w") as f:
            json.dump("x", f)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        hang = ("import runpy, socket, sys, time; socket.getfqdn = lambda *a: time.sleep(600); "
                "path = sys.argv.pop(1); runpy.run_path(path, run_name='__main__')")
        srv = subprocess.Popen([sys.executable, "-c", hang, server, str(port), text],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.addCleanup(srv.communicate)
        self.addCleanup(srv.kill)
        deadline, probe = time.time() + 10, "no probe yet"
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    self.assertEqual(r.status, 200)
                    return
            except OSError as e:
                probe = repr(e)
            if srv.poll() is not None:
                self.fail(f"fake server exited with {srv.returncode}: {srv.communicate()[1]}")
            time.sleep(0.2)
        self.fail(f"fake server not answering /health 10 s after launch with getfqdn hanging: {probe}")

    def test_race_client(self):
        """race_client.py's main() as comp_driver.sh runs it, against a fake server that sends no usage: the token
        count comes from re-encoding the text, and the reference match from decoding the reference ids."""
        text = "def f(x):\n    return x * 2  # double it, ünïcödé too\n<think>\n"
        ids = self.encode(self.tok, [text])[0]["ids"]
        k = len(ids) // 2
        files = {"server.py": FAKE_SERVER, "text.json": json.dumps(text), "prompt.ids": "1 2 3 4 5 6 7 8\n",
                 "ref.ids": " ".join(map(str, ids[:k] + [IM_END])) + "\n", "ref2.ids": " ".join(map(str, ids)) + "\n"}
        for name, body in files.items():
            with open(os.path.join(self.tmp, name), "w") as f:
                f.write(body)
        p = lambda name: os.path.join(self.tmp, name)
        for v in VERSIONS:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            cmd = f"{shlex.quote(self.python[v])} {shlex.quote(p('server.py'))} {{port}} {shlex.quote(p('text.json'))}"
            out = self.py(v, "tools/bench/race_client.py", "--engine", "fake", "--server-cmd", cmd,
                          "--port", str(port), "--load-timeout", "30", "--ids", p("prompt.ids"), "--gen", "16",
                          "--tokenizer", self.tok, "--ref", p("ref.ids"), "--ref2", p("ref2.ids"),
                          "--log", p(f"server-{v}.log"), log=p(f"server-{v}.log"))
            row = json.loads(out.strip().splitlines()[-1])
            self.assertEqual((row["gen"], row["gen_tokens_from"]), (len(ids), "re-encoded text"), v)
            self.assertEqual((row["tokens_matched_vs_mlxvlm"], row["tokens_matched_vs_eryth"]), (k, len(ids)), v)

    def test_mode_sweep_snippet(self):
        """The prompt-id script tools/mode_sweep.sh writes to mk.py and runs with whatever tokenizers is installed."""
        src = read(os.path.join(ROOT, "tools", "mode_sweep.sh"))
        m = re.search(r"cat > \"\$W/mk.py\" <<'EOF'\n(.*?)\nEOF\n", src, re.S)
        self.assertIsNotNone(m, "tools/mode_sweep.sh: no mk.py heredoc found")
        got = {}
        for v in VERSIONS:
            out = os.path.join(self.tmp, "sweep.ids")
            self.py(v, "-c", m.group(1), self.model, out)
            got[v] = [int(x) for x in read(out).split()]
            self.assertEqual((got[v][0], got[v][-2]), (IM_START, THINK), v)
        self.assertEqual(*got.values())

    def test_driver_snippets(self):
        want = len(self.encode(self.tok, [read(self.src)])[0]["ids"])
        for name, snip in driver_snippets():
            for v in VERSIONS:
                out = os.path.join(self.tmp, "x.ids")
                printed = self.py(v, "-c", snip, self.tok, self.src, out)
                self.assertIn("roundtrip ok", printed, f"{name}, tokenizers {v}")
                self.assertEqual(len(read(out).split()), want, f"{name}, tokenizers {v}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
