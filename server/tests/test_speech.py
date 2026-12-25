"""The speech server (`eryth server` with a Breeze TTS 2 model) against server/mock_breeze.py: clients that leave, ask for
too much or send too much."""
import json
import os
import random
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from tokenizers import Regex, Tokenizer, models, pre_tokenizers

from util import SERVER

from backend import SERVER_CMD, _free_port


class TestSpeech(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        d = Path(td.name)
        (d / "config.json").write_text('{"model_type": "breeze_tts"}')
        tok = Tokenizer(models.WordLevel({"?": 0}, unk_token="?"))  # one token per character
        tok.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")
        tok.save(str(d / "tokenizer.json"))
        self.model, self.log = d, d / "log"

    def serve(self, *args, **env):
        self.port = _free_port()
        engine = f"{sys.executable} {SERVER / 'mock_breeze.py'}"
        proc = subprocess.Popen([*SERVER_CMD, "--model", str(self.model), "--engine", engine, "--port", str(self.port), *args],
                                env={**os.environ, "MOCK_LOG": str(self.log), **env},
                                stderr=None if os.environ.get("ERYTH_TEST_LOG") else subprocess.DEVNULL)
        self.addCleanup(proc.wait, 10)
        self.addCleanup(proc.terminate)
        for _ in range(200):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2):
                    return
            except OSError:
                time.sleep(0.05)
        self.fail("the speech server did not become ready")

    def speak(self, **body):
        """(status, the reply's body) of one request."""
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/audio/speech",
                                     json.dumps({"input": "Hi.", "normalize": False, **body}).encode())
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def connect(self, data):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=20)
        self.addCleanup(s.close)
        s.sendall(data)
        return s

    def count(self, cmd):
        """How often the engine got this command; "info" comes once per start."""
        return self.log.read_text().split().count(cmd)

    def assert_speaks(self, seed):
        code, wav = self.speak(seed=seed, stream=True)
        self.assertEqual(code, 200)
        pcm = struct.unpack(f"<{(len(wav) - 44) // 2}h", wav[44:])
        self.assertEqual(len(pcm), 19200)
        self.assertEqual({round(x / 32767 * 1000) for x in pcm}, {seed})

    def request(self, **body):
        """A connection that has sent a streaming request."""
        data = json.dumps({"input": "Hi.", "normalize": False, "stream": True, **body}).encode()
        return self.connect(b"POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(data) + data)

    def test_client_that_leaves(self):
        # at any moment: before the headers, between two chunks, while the last ones are sent
        self.serve(MOCK_CHUNK_S="0.002")
        rng = random.Random(7)
        for i in range(100):
            s = self.request(seed=100 + i)
            time.sleep(rng.uniform(0, 0.03))
            s.close()
            self.assert_speaks(300 + i)
        self.assertEqual(self.count("info"), 1)

    def test_engine_that_hangs_up(self):
        hangup = Path(self.model, "hangup")
        self.serve(MOCK_HANGUP=str(hangup))
        hangup.touch()
        s = self.request(seed=100)
        self.assertTrue(s.recv(4096))
        s.close()  # the server's cancel meets a closed pipe
        self.assert_speaks(200)
        self.assertEqual(self.count("info"), 2)

    def test_too_long_is_refused(self):
        self.serve()
        for body in ({"input": "7" * 600}, {"instruct": "x" * 600}, {"input": "Hi.\n" + "7" * 600}):
            for stream in (False, True):
                with self.subTest(body=str(body)[:30], stream=stream):
                    code, reply = self.speak(stream=stream, **body)
                    self.assertEqual(code, 400)
                    self.assertIn("at most 512", json.loads(reply)["detail"])
        self.assert_speaks(200)
        self.assertEqual(self.count("info"), 1)

    def test_long_instruct_of_many_lines(self):
        self.serve()
        code, reply = self.speak(input="a\n" * 1000, instruct="x" * 100_000)
        self.assertEqual((code, self.count("check")), (400, 1))  # its other 999 segments were not prepared

    def test_body_over_the_limit_is_not_read(self):
        self.serve()
        head = b"POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\n"
        s = self.connect(head + b"Content-Length: 5000000000\r\n\r\n")
        self.assertIn(b" 413 ", s.recv(4096))
        # no length given: refused once the limit is passed, though the body has not ended
        s = self.connect(head + b"Transfer-Encoding: chunked\r\n\r\n")
        try:
            for _ in range(5):
                s.sendall(b"100000\r\n" + b"x" * (1 << 20) + b"\r\n")
        except OSError:
            pass  # closed while we were sending
        try:
            self.assertIn(b" 413 ", s.recv(4096))
        except ConnectionResetError:
            pass
        self.assert_speaks(200)

    def test_body_that_stops_coming(self):
        self.serve("--http-timeout", "1")
        s = self.connect(b"POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\n{")
        self.assertIn(b" 408 ", s.recv(4096))


if __name__ == "__main__":
    unittest.main()
