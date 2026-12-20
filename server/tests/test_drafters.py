"""eryth drafters: header, name and host checks (selftest-drafters), and http_fetch against a local server.

No model, no GPU, no network beyond 127.0.0.1. ERYTH_BIN: the eryth binary (default ../../build/eryth).
"""
import hashlib
import json
import http.server
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

BIN = os.environ.get("ERYTH_BIN") or str(Path(__file__).resolve().parent.parent.parent / "build" / "eryth")
BLOB = bytes(range(256)) * 40  # 10,240 bytes
SEEN = []  # (path, Host header, Authorization header) of every request


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send(self, code, body=b"", headers=()):
        self.send_response(code)
        for k, v in headers:
            self.send_header(k, v)
        if not any(k == "Content-Length" for k, _ in headers):
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        SEEN.append((self.path, self.headers.get("Host", ""), self.headers.get("Authorization")))
        port = self.server.server_address[1]
        rng = self.headers.get("Range")
        path = self.path.split("?")[0]
        if path in ("/ok", "/cdn"):
            if rng:
                a, b = (int(x) for x in rng.split("=")[1].split("-"))
                self.send(206, BLOB[a:b + 1], [("Content-Range", f"bytes {a}-{b}/{len(BLOB)}")])
            else:
                self.send(200, BLOB)
        elif path == "/norange":  # ignores Range: the whole (large) file with 200
            self.send(200, BLOB * 100)
        elif path == "/badrange":  # other bytes than asked for
            self.send(206, BLOB[:8], [("Content-Range", f"bytes 100-107/{len(BLOB)}")])
        elif path == "/biglen":  # says more than the cap up front
            self.send(200, BLOB)
        elif path == "/bigstream":  # no length given; the body runs past the cap
            self.send_response(200)
            self.send_header("Connection", "close")
            self.end_headers()
            for _ in range(10):
                self.wfile.write(BLOB)
            self.close_connection = True
        elif path == "/redir-same":
            self.send(302, headers=[("Location", "/ok")])
        elif path == "/redir-cdn":
            self.send(302, headers=[("Location", f"http://localhost:{port}/cdn")])
        elif path == "/redir-off":
            self.send(302, headers=[("Location", f"http://127.0.0.2:{port}/ok")])
        elif path == "/redir-https-off":
            self.send(302, headers=[("Location", "https://example.com/ok")])
        else:
            self.send(404)


class Server(http.server.ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass  # the client hanging up early is what several tests do


class DraftersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not Path(BIN).is_file():
            raise unittest.SkipTest(f"no eryth binary at {BIN}")
        cls.srv = Server(("127.0.0.1", 0), Handler)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def fetch(self, path, a=0, b=0, cap=1 << 20, cdn=None, token="tok-secret"):
        SEEN.clear()
        args = [BIN, "selftest-drafters", "fetch", f"http://127.0.0.1:{self.port}{path}", str(a), str(b), str(cap)]
        if cdn:
            args.append(cdn)
        env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
        env["HF_TOKEN"] = token
        return subprocess.run(args, capture_output=True, text=True, timeout=60, env=env)

    def ok(self, r, body):
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split(), ["ok", str(len(body)), hashlib.sha256(body).hexdigest()])

    def failed(self, r, why):
        self.assertNotEqual(r.returncode, 0, r.stdout)
        self.assertIn(why, r.stderr)
        self.assertNotIn("retry", r.stderr)  # refused at once, not retried

    def test_selftest(self):
        r = subprocess.run([BIN, "selftest-drafters"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(r.stdout.startswith("ok: "), r.stdout)

    def test_token_is_read_only_to_download(self):
        # a token file that blocks when read (a FIFO): commands that download nothing must not open it
        with tempfile.TemporaryDirectory() as home:
            hf = Path(home) / ".cache" / "huggingface"
            hf.mkdir(parents=True)
            os.mkfifo(hf / "token")
            env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
            env["HOME"] = home
            for args in (["selftest-dist"], ["selftest-spec"]):
                r = subprocess.run([BIN, *args], capture_output=True, text=True, timeout=20, env=env)
                self.assertEqual(r.returncode, 0, (args, r.stderr))

    def test_range_and_whole(self):
        self.ok(self.fetch("/ok", 100, 300), BLOB[100:300])
        self.ok(self.fetch("/ok"), BLOB)
        self.assertEqual(SEEN[0][2], "Bearer tok-secret")  # the pinned host gets the token

    def test_range_ignored(self):
        self.failed(self.fetch("/norange", 0, 8), "ignored the Range header")

    def test_wrong_content_range(self):
        self.failed(self.fetch("/badrange", 0, 8), "Content-Range")

    def test_whole_file_over_cap(self):
        self.failed(self.fetch("/biglen", cap=1000), "more than 1000")
        self.failed(self.fetch("/bigstream", cap=50000), "longer than 50000")

    def test_range_over_cap(self):
        r = self.fetch("/ok", 0, (256 << 20) + 1)
        self.failed(r, "more than")
        self.assertEqual(SEEN, [])  # refused before any request

    def test_redirects(self):
        self.ok(self.fetch("/redir-same", 0, 64), BLOB[:64])
        self.failed(self.fetch("/redir-off", 0, 8), "redirect to 127.0.0.2 refused")
        self.failed(self.fetch("/redir-https-off", 0, 8), "redirect to example.com refused")
        self.assertEqual([p for p, _, _ in SEEN], ["/redir-https-off"])

    def test_cdn_gets_no_token(self):
        self.ok(self.fetch("/redir-cdn", 0, 64, cdn="localhost"), BLOB[:64])
        auth = {p: a for p, _, a in SEEN}
        self.assertEqual(auth["/redir-cdn"], "Bearer tok-secret")
        self.assertIsNone(auth["/cdn"])
        # without the CDN host allowed, the same redirect is refused
        self.failed(self.fetch("/redir-cdn", 0, 64), "redirect to localhost refused")



def glimmer_config(nlayer=4):
    """A Muse Glimmer config.json the engine's shape check accepts (no weights needed for the drafter lookup)."""
    types = ["full_attention" if i % 4 == 3 else "sliding_attention" for i in range(nlayer)]
    return {"model_type": "muse_glimmer",
            "quantization_config": {"quant_method": "fractional_q4", "group_size": 256},
            "text_config": {"num_hidden_layers": nlayer, "hidden_size": 1024, "intermediate_size": 2048,
                            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128, "vocab_size": 4096,
                            "sliding_window": 256, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
                            "output_multiplier": 0.196, "final_logit_softcapping": 20.0,
                            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "layer_types": types,
                            "layer_rope_theta": [0 if t == "full_attention" else 500000.0 for t in types]}}


class GlimmerLookup(unittest.TestCase):
    """`eryth drafters --model GLIMMER --list`: where the Glimmer engine finds its DFlash 2 drafter."""

    def list(self, model, cache):
        env = dict(os.environ, ERYTH_CACHE=str(cache))
        r = subprocess.run([BIN, "drafters", "--model", str(model), "--list"], capture_output=True, text=True,
                           timeout=30, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.strip()

    def drafter(self, d, hidden=1024, vocab=4096):
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"], "hidden_size": hidden,
                                                   "vocab_size": vocab, "dflash_config": {"block_size": 16}}))
        (d / "model.safetensors").write_bytes(b"")

    def test_lookup(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            model, cache = t / "models" / "G", t / "cache"
            model.mkdir(parents=True)
            (model / "config.json").write_text(json.dumps(glimmer_config()))
            self.assertEqual(self.list(model, cache), "dflash: none")
            # where `eryth drafters` puts it, one level below the dirs the Qwen4 lookup searches
            self.drafter(cache / "glimmer" / "dflash2")
            self.assertEqual(self.list(model, cache), f"dflash: {cache / 'glimmer' / 'dflash2'}")
            # beside the model as <model>-assistant comes first
            self.drafter(t / "models" / "G-assistant")
            self.assertEqual(self.list(model, cache), f"dflash: {t / 'models' / 'G-assistant'}")

    def test_wrong_shape_is_not_taken(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            model, cache = t / "G", t / "cache"
            model.mkdir()
            (model / "config.json").write_text(json.dumps(glimmer_config()))
            self.drafter(cache / "glimmer" / "dflash2", hidden=2048)  # another target's drafter
            self.assertEqual(self.list(model, cache), "dflash: none")

if __name__ == "__main__":
    unittest.main()
