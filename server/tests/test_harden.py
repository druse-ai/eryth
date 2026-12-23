"""Clients that misbehave and engines that fail: no request may hold the server, its memory, its queue or its prompt
cache for longer than it has to."""
import contextlib
import http.client
import json
import os
import re
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

from util import MODEL_DIR, needs_model

from backend import SERVER_CMD, HTTPError
from test_server import body, make_server

HI = [{"role": "user", "content": "Hi"}]
OK = "Fine.</think>Ok.<|im_end|>"
LONG = "Long.</think>" + "word " * 1500 + "<|im_end|>"


class Base(unittest.TestCase):
    srv = None

    def serve(self, *a, **kw):
        self.srv = make_server(*a, **kw)
        return self.srv

    def tearDown(self):
        if self.srv:
            self.srv.engine.stop()
            os.unlink(self.srv.script_path)

    def connect(self, data=b""):
        s = socket.create_connection(("127.0.0.1", self.srv.port), timeout=20)
        self.addCleanup(s.close)
        if data:
            s.sendall(data)
        return s

    def send(self, b, length=None):
        """POST a chat completion on its own connection, without waiting for the answer."""
        data = json.dumps(b).encode()
        return self.connect(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n"
                            % (len(data) if length is None else length) + data)

    @staticmethod
    def read_all(s):
        out = b""
        try:
            while chunk := s.recv(1 << 20):
                out += chunk
        except ConnectionResetError:
            pass
        return out

    def queue(self):
        return self.srv.get("/health")["queue"]

    def wait(self, cond, seconds=10):
        t0 = time.time()
        while not cond():
            self.assertLess(time.time() - t0, seconds, "timed out")
            time.sleep(0.02)


@needs_model
class TestLongTexts(Base):
    def chat(self, text):
        """(status, reply)"""
        c = http.client.HTTPConnection("127.0.0.1", self.srv.port, timeout=60)
        c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": 1}))
        r = c.getresponse()
        with contextlib.closing(c):
            return r.status, json.loads(r.read())

    def memory(self):
        """What the server holds, in MB."""
        return int(subprocess.run(["ps", "-o", "rss=", "-p", str(self.srv.proc.pid)], capture_output=True, text=True).stdout) >> 10

    def test_far_too_long(self):
        self.serve([OK], ctx=32768)
        self.chat("hello")
        before = self.memory()
        code, r = self.chat("some words of a text " * ((12 << 20) // 21))
        self.assertEqual((code, r["error"]["type"]), (400, "exceed_context_size_error"))
        self.assertIn("exceeds the available context size", r["error"]["message"])
        self.assertLess(self.memory() - before, 400)

    def test_the_longest_tokens_there_are(self):
        # 32,000 tokens of 128 spaces: 4 MB that fit
        self.serve([OK], ctx=32768)
        code, r = self.chat(" " * (128 * 32000) + "x")
        self.assertEqual(code, 200, r)
        self.assertTrue(32000 <= r["usage"]["prompt_tokens"] < 32100, r["usage"])
        self.assertEqual(self.chat(" " * (128 * 33000) + "x")[0], 400)

    def test_a_long_run_of_one_kind(self):
        # over 10 million steps back in one match of the tokenizer's pattern: more than Oniguruma allows by itself
        self.serve([OK] * 2, ctx=262144)
        for text in (" " * 12_000_000, " " * 12_000_000 + "x"):
            code, r = self.chat(text)
            self.assertEqual(code, 200, r)


@needs_model
class TestSlowClients(Base):
    def test_stalled_requests_are_closed(self):
        self.serve([OK], server_args=("--http-timeout", "2", "--keep-alive", "3"))
        t0 = time.time()
        idle = self.connect()
        head = self.connect(b"POST /v1/chat/completions HTTP/1.1\r\nHost:")
        part = self.send({"messages": HI}, length=10000)
        self.read_all(idle)
        self.read_all(head)
        self.assertIn(b" 408 ", self.read_all(part).split(b"\r\n")[0])
        self.assertLess(time.time() - t0, 15)
        # waiting for a slow answer is not stalling
        self.srv.complete(body(HI))

    def test_idle_connection_is_kept_alive(self):
        self.serve([OK] * 4, server_args=("--http-timeout", "1", "--keep-alive", "5"))
        s = self.connect()
        data = json.dumps(body(HI)).encode()
        req = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(data) + data

        def answer():
            s.sendall(req)
            out = b""
            while b"\r\n\r\n" not in out or not out.rstrip().endswith(b"}"):
                chunk = s.recv(1 << 16)
                if not chunk:
                    break
                out += chunk
            return out
        self.assertIn(b" 200 ", answer().split(b"\r\n")[0])
        time.sleep(2.5)                                # idle for longer than --http-timeout
        self.assertIn(b" 200 ", answer().split(b"\r\n")[0])
        t0 = time.time()
        self.assertEqual(self.read_all(s), b"")        # closed once idle for --keep-alive
        self.assertLess(time.time() - t0, 15)

    def test_waiting_for_the_model_is_not_a_stall(self):
        self.serve([LONG], MOCK_TOKEN_S=0.02, server_args=("--http-timeout", "1"))
        t0 = time.time()
        self.assertEqual(self.srv.complete(body(HI, max_tokens=200))["usage"]["completion_tokens"], 200)
        self.assertGreater(time.time() - t0, 3)

    def test_trickling_body_has_a_deadline(self):
        self.serve([OK], server_args=("--http-timeout", "1"))   # a body gets 10 s in all, however it trickles
        s = self.send({"messages": HI}, length=10000)
        t0 = time.time()
        with self.assertRaises(OSError):
            while time.time() - t0 < 40:
                s.sendall(b" ")
                time.sleep(0.2)
        self.assertLess(time.time() - t0, 30)

    def test_client_that_stops_reading(self):
        # ~9 MB of events, more than the socket buffers hold
        self.serve(["x</think>" + "word " * 40000 + "<|im_end|>", OK], ctx=100000,
                   server_args=("--http-timeout", "2"))
        s = self.connect()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        data = json.dumps({"messages": HI, "stream": True}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(data) + data)
        self.srv.complete(body(HI))
        time.sleep(5)
        self.assertNotIn(b"[DONE]", self.read_all(s))

    def test_connection_limit(self):
        self.serve([OK], server_args=("--max-connections", "4"))
        self.wait(lambda: self.queue() == 0)
        held = [self.connect() for _ in range(12)]
        time.sleep(1)
        refused = 0
        for s in held:
            s.settimeout(1)
            try:
                refused += s.recv(100).startswith(b"HTTP/1.1 503")
            except (TimeoutError, ConnectionResetError):
                pass
        self.assertGreaterEqual(refused, 8)
        for s in held:
            s.close()
        time.sleep(1)
        self.srv.complete(body(HI))

    def test_memory_for_bodies_is_bounded(self):
        self.serve([OK])
        mb = b" " * (1 << 20)
        held = []
        for _ in range(4):
            s = self.connect(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 67108864\r\n\r\n")
            for _ in range(63):
                s.sendall(mb)
            held.append(s)
        time.sleep(1)
        s = self.connect(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 67108864\r\n\r\n")
        try:
            for _ in range(63):
                s.sendall(mb)
        except OSError:
            pass
        self.assertIn(b" 503 ", self.read_all(s).split(b"\r\n")[0])
        for s in held:
            s.close()
        time.sleep(1)
        self.srv.complete(body(HI))                 # the memory is free again


@needs_model
class TestGoneClients(Base):
    def test_plain_request_stops_when_its_client_leaves(self):
        self.serve([LONG, OK], MOCK_TOKEN_S=0.02)      # 30 s of tokens
        s = self.send(body(HI))
        time.sleep(1)
        s.close()
        t0 = time.time()
        self.srv.complete(body(HI))
        self.assertLess(time.time() - t0, 10)

    def test_leaving_the_queue_gives_the_place_back(self):
        self.serve([LONG, OK, OK], MOCK_TOKEN_S=0.01, max_queue=1)
        first = self.send(body(HI))
        self.wait(lambda: self.srv.get("/health")["queue"] == 0)
        time.sleep(0.5)
        for stream in (False, True):
            waiting = self.send(body(HI, stream=stream))
            self.wait(lambda: self.queue() == 1)
            with self.assertRaises(HTTPError) as e:
                self.srv.complete(body(HI))
            self.assertEqual(e.exception.code, 503)
            waiting.close()
            self.wait(lambda: self.queue() == 0, 10)
        threading.Timer(0.5, first.close).start()
        self.srv.complete(body(HI))                    # queued, then answered

    def test_prefill_stops_between_pieces_and_keeps_what_is_in(self):
        self.serve([OK] * 3, ctx=100000, MOCK_PREFILL_S=0.0001)   # 0.8 s per piece of 8192
        long = body([{"role": "user", "content": "word " * 60000}], tools=None)
        s = self.send(long)
        time.sleep(3)                                  # about 3 of the 8 pieces are in
        s.close()
        r = self.srv.complete(long)
        t = r["timings"]
        self.assertEqual((t["cache_source"], t["cache_n"] % 8192), ("live", 0))
        self.assertGreater(t["cache_n"], 0)
        self.assertEqual(t["cache_n"] + t["prompt_n"], r["usage"]["prompt_tokens"])
        self.assertAlmostEqual(t["prompt_ms"], 8.7 * t["prompt_n"], delta=1)
        self.assertEqual(self.srv.last["gen"]["state"], self.srv.last["prompt_ids"])


@needs_model
class TestEngineErrors(Base):
    def test_extreme_sampling_values_do_not_reach_the_engine(self):
        self.serve([OK] * 8)
        self.srv.complete(body(HI))
        for v, want in (({"top_p": 0}, (0, 1, 20)), ({"top_p": 1e-60}, (0, 1, 20)), ({"top_k": 1e12}, (1, 0.95, 2**31 - 1)),
                        ({"temperature": 1e39}, (3.4028235e38, 0.95, 20)), ({"temperature": 1e-60}, (1e-60, 0.95, 20))):
            self.srv.complete(body(HI, **v))
            s = self.srv.last["gen"]["sampling"]
            self.assertEqual((float(f"{s['temperature']:.8g}"), s["top_p"], s["top_k"]), want, v)
        self.assertEqual(list(self.srv.cache.snaps), ["p1"])
        self.assertEqual(self.srv.restarts, 0)

    def test_refused_generate_keeps_the_cache(self):
        self.serve([OK] * 8, MOCK_REFUSE_SEED=666)
        convo = [{"role": "user", "content": "One."}]
        self.srv.complete(body(convo))
        for stream in (False, True):
            with self.assertRaises(HTTPError) as e:
                self.srv.complete(body(HI, seed=666, stream=stream))
            self.assertIn("refused", e.exception.message)
        self.assertEqual(list(self.srv.cache.snaps), ["p1", "p2"])
        self.assertEqual(self.srv.complete(body(convo))["timings"]["cache_source"], "p1")

    def test_engine_that_comes_back_later(self):
        with tempfile.TemporaryDirectory() as d:
            block = os.path.join(d, "block")
            self.serve([OK] * 8, MOCK_DIE_AFTER=7, MOCK_NO_START=block)
            self.srv.complete(body(HI))
            open(block, "w").close()
            with self.assertRaises(HTTPError) as e:    # the engine dies, and cannot start again
                self.srv.complete(body([{"role": "user", "content": "two"}]))
            self.assertEqual(e.exception.code, 500)
            with self.assertRaises(HTTPError) as e:
                self.srv.complete(body(HI))
            self.assertEqual(e.exception.code, 503)
            os.unlink(block)

            def up():
                try:
                    return self.srv.complete(body(HI))["choices"][0]["message"]["content"] == "Ok."
                except HTTPError as err:
                    self.assertEqual(err.code, 503)
            self.wait(up, 30)

    def test_requests_are_checked_while_the_engine_is_away(self):
        with tempfile.TemporaryDirectory() as d:
            block = os.path.join(d, "block")
            self.serve([OK] * 8, MOCK_DIE_AFTER=3, MOCK_NO_START=block)
            open(block, "w").close()
            with self.assertRaises(HTTPError):
                self.srv.complete(body(HI))
            with self.assertRaises(HTTPError) as e:
                self.srv.complete(body(HI, top_p=7))
            self.assertEqual(e.exception.code, 400)

    def test_line_that_is_not_json_restarts_the_engine(self):
        with tempfile.TemporaryDirectory() as d:
            garbage = os.path.join(d, "garbage")
            self.serve([OK] * 8, MOCK_GARBAGE=garbage)
            open(garbage, "w").close()
            r = self.srv.complete(body(HI))
            self.assertEqual((r["choices"][0]["message"]["content"], self.srv.restarts), ("Ok.", 1))

    def test_engine_that_closes_its_pipe_does_not_end_the_server(self):
        with tempfile.TemporaryDirectory() as d:
            hangup = os.path.join(d, "hangup")
            self.serve([OK] * 8, MOCK_HANGUP=hangup)
            open(hangup, "w").close()
            for _ in range(2):  # one of them may get an error
                try:
                    r = self.srv.complete(body(HI))
                except HTTPError as e:
                    self.assertGreaterEqual(e.code, 500)
            self.assertEqual((r["choices"][0]["message"]["content"], self.srv.restarts), ("Ok.", 1))


class TestStatusLines(Base):
    """One status line per request on stderr: on with --log-requests or ERYTH_LOG=1, else only on a terminal."""

    def serve_logged(self, *a, env_log=None, **kw):
        log = tempfile.NamedTemporaryFile("w+", suffix=".log")
        self.addCleanup(log.close)
        old = os.environ.pop("ERYTH_LOG", None)
        if env_log is not None:
            os.environ["ERYTH_LOG"] = env_log
        try:
            self.serve(*a, stderr=log, **kw)
        finally:
            os.environ.pop("ERYTH_LOG", None)
            if old is not None:
                os.environ["ERYTH_LOG"] = old
        return lambda: Path(log.name).read_text()

    def test_one_line_per_request(self):
        log = self.serve_logged([OK, LONG, OK], MOCK_TOKEN_S=0.02, mtp=2, server_args=("--log-requests",))
        self.srv.complete(body(HI))
        s = self.send(body(HI))                        # 30 s of tokens; its client leaves
        time.sleep(1)
        s.close()
        self.srv.complete(body(HI))
        with self.assertRaises(HTTPError):
            self.srv.complete(body(HI, temperature=-1))
        self.wait(lambda: "refused 400" in log())
        text = log()
        self.assertRegex(text, r"\[\d\d:\d\d:\d\d\] engine ready in \d+\.\d s: \S+ \S+-bit · ctx 32768 · kv \S+ · mtp2\n")
        self.assertRegex(text, r"\[\d\d:\d\d:\d\d\] #1 prompt (\d+) \(cache 0\) prefill \d+ t/s · decode \d+ @ "
                               r"[\d.]+ t/s · mtp2 acc 0\.\d\d · stop · [\d.]+ s\n")
        self.assertRegex(text, r"#2 prompt \d+ \(cache \d+\).* · client gone · ")
        self.assertRegex(text, r"#3 prompt \d+ \(cache \d+\)")
        self.assertIn("] refused 400: temperature must be at least 0, got -1.0\n", text)
        self.assertNotIn("engine ready: {", text)

    def test_env_turns_them_on(self):
        log = self.serve_logged([OK], env_log="1")
        self.srv.complete(body(HI))
        self.wait(lambda: "#1 prompt" in log())

    def test_off_when_stderr_is_not_a_terminal(self):
        for kw in ({}, {"server_args": ("--no-log-requests",), "env_log": "1"}):
            log = self.serve_logged([OK, OK], **kw)
            self.srv.complete(body(HI))
            self.srv.complete(body(HI))
            self.srv.engine.stop()
            os.unlink(self.srv.script_path)
            self.srv = None
            text = log()
            self.assertIn("engine ready: {", text)     # the engine's start is logged either way
            self.assertNotIn("#1", text)


@needs_model
class TestArgs(unittest.TestCase):
    def test_bad_values(self):
        for flag, v in (("--spec", "4"), ("--spec", "-1"), ("--max-connections", "0"), ("--http-timeout", "0"),
                        ("--http-timeout", "nan"), ("--keep-alive", "0"), ("--keep-alive", "x")):
            r = subprocess.run([*SERVER_CMD, "--model", str(MODEL_DIR), flag, v], capture_output=True, text=True,
                               timeout=20)
            self.assertEqual(r.returncode, 2, r)
            self.assertTrue(re.search(f"argument {flag}: invalid value", r.stderr), r.stderr)


if __name__ == "__main__":
    unittest.main()
