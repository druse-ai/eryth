"""Which server the tests run against.

    ERYTH_RUST unset                  the Python server in server/ (server.py, qwen4chat.py, engine.py)
    ERYTH_RUST=<eryth binary>         the Rust server (server-rs/): `<binary> server ...`

The test cases stay in the test files; this module gives the Rust server the same Python interface they use.
The chat formatting (render, encode, normalize_messages, parse_output, IncrementalDecoder, StreamParser) goes
through `eryth server --harness` (JSON lines on stdin/stdout); Server runs `eryth server --test-hooks` as a process
and reads its internals (last request, cache, engine) over HTTP.
"""
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from util import MODEL_DIR, SERVER

RUST = os.environ.get("ERYTH_RUST")

if not RUST:
    from engine import EngineError  # noqa: F401
    from qwen4chat import (ChatFormat, IncrementalDecoder, StreamParser, TemplateError,  # noqa: F401
                           find_stop, normalize_messages, parse_output, template_kwargs, thinking_on)
    from server import HTTPError, Server, make_handler  # noqa: F401

    SERVER_CMD = [sys.executable, str(SERVER / "server.py")]

    def serve_http(srv):
        """Serve `srv` (a started Server) over HTTP on a free port -> (port, shutdown)."""
        from http.server import ThreadingHTTPServer
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(srv))
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        threading.Thread(target=srv.worker, daemon=True).start()

        def shutdown():
            httpd.shutdown()
            httpd.server_close()
        return httpd.server_address[1], shutdown

else:
    SERVER_CMD = [RUST, "server"]

    class TemplateError(ValueError):
        pass

    class EngineError(RuntimeError):
        pass

    class _Harness:
        def __init__(self):
            self.proc = None
            self.lock = threading.Lock()

        def __call__(self, op, **fields):
            with self.lock:
                if self.proc is None or self.proc.poll() is not None:
                    self.proc = subprocess.Popen([RUST, "server", "--harness", "--model", str(MODEL_DIR)],
                                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                self.proc.stdin.write(json.dumps({"op": op, **fields}) + "\n")
                self.proc.stdin.flush()
                r = json.loads(self.proc.stdout.readline())
            if "error" in r:
                raise (TemplateError if r.get("kind") == "TemplateError" else RuntimeError)(r["error"])
            return r

    harness = _Harness()

    class ChatFormat:
        def __init__(self, model_dir):
            assert Path(model_dir) == Path(MODEL_DIR), "the harness serves MODEL_DIR"
            info = harness("info")
            self.stop_ids, self.im_end = info["stop_ids"], info["im_end"]

        def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
            return harness("render", messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                           kwargs=kwargs)["text"]

        def encode(self, text):
            return harness("encode", text=text)["ids"]

        def decode(self, ids):
            return harness("decode", ids=list(ids))["text"]

    def normalize_messages(messages):
        return harness("normalize", messages=messages)["messages"]

    def template_kwargs(body):
        return harness("template_kwargs", body=body)["kwargs"]

    def thinking_on(kwargs):
        return harness("thinking_on", kwargs=kwargs)["on"]

    def find_stop(text, stops, start=0):
        return harness("find_stop", text=text, stops=stops, start=start)["index"]

    def parse_output(text, thinking, tools=None, finished=True):
        r = harness("parse", text=text, thinking=thinking, tools=tools, finished=finished)
        return r["reasoning"], r["content"], r["calls"]

    class IncrementalDecoder:
        def __init__(self, fmt):
            self.h = harness("dec_new")["h"]

        def add(self, ids):
            return harness("dec_add", h=self.h, ids=list(ids))["piece"]

        def flush(self):
            return harness("dec_flush", h=self.h)["piece"]

    class StreamParser:
        def __init__(self, thinking, tools=None, stop=None):
            self.h = harness("parser_new", thinking=thinking, tools=tools, stop=stop)["h"]
            self.stopped = False

        def _do(self, op, **kw):
            r = harness(op, h=self.h, **kw)
            self.stopped = r["stopped"]
            return r["deltas"]

        def feed(self, piece):
            return self._do("parser_feed", piece=piece)

        def finish(self, finished):
            return self._do("parser_finish", finished=finished)

    class HTTPError(Exception):
        def __init__(self, code, message, etype="invalid_request_error"):
            super().__init__(message)
            self.code, self.message, self.etype = code, message, etype

    def _free_port():
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        p = s.getsockname()[1]
        s.close()
        return p

    class _Engine:
        def __init__(self, srv):
            self.srv = srv

        @property
        def cmd(self):
            return self.srv.state()["engine_cmd"]

        def call(self, cmd, **fields):
            r = self.srv.post("/test/engine", {"cmd": cmd, **fields})
            if not r.get("ok"):
                raise EngineError(r.get("error"))
            return r

        def stop(self):
            self.srv.stop()

    class _Cache:
        def __init__(self, srv):
            self.srv = srv

        @property
        def snaps(self):
            return self.srv.state()["snapshots"]

        @property
        def totals(self):
            return self.srv.state()["totals"]

        @property
        def live(self):
            return self.srv.state()["live"]

    class Server:
        """The Rust server as a process, with the attributes the tests read from server.Server."""

        def __init__(self, a):
            self.a = a
            self.port = _free_port()
            self.base = f"http://127.0.0.1:{self.port}"
            self.proc = None
            self.engine = _Engine(self)
            self.cache = _Cache(self)

        def start_engine(self):
            a = self.a
            cmd = [*SERVER_CMD, "--model", a.model, "--engine", a.engine, "--ctx", str(a.ctx), "--port", str(self.port),
                   "--snapshots", str(a.snapshots), "--snapshot-gb", str(a.snapshot_gb), "--spec", str(a.spec),
                   "--max-queue", str(getattr(a, "max_queue", 64)), "--test-hooks"]
            if getattr(a, "cache_generated", False):
                cmd.append("--cache-generated")
            for flag, v in (("--model-id", a.model_id), ("--kv", a.kv), ("--engine-args", a.engine_args or None),
                            ("--engine-log", a.engine_log), ("--stats-log", a.stats_log)):
                if v is not None:
                    cmd += [flag, str(v)]
            self.proc = subprocess.Popen(cmd, env=dict(os.environ), stderr=None if os.environ.get("ERYTH_TEST_LOG")
                                         else subprocess.DEVNULL)
            for _ in range(600):
                if self.proc.poll() is not None:
                    raise RuntimeError(f"eryth server exited {self.proc.returncode}")
                try:
                    with urllib.request.urlopen(self.base + "/health", timeout=2) as r:
                        if r.status == 200:
                            return
                except (urllib.error.URLError, OSError):
                    pass
                time.sleep(0.05)
            raise RuntimeError("eryth server did not become ready")

        def stop(self):
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait(10)

        def get(self, path):
            with urllib.request.urlopen(self.base + path, timeout=30) as r:
                return json.load(r)

        def post(self, path, obj):
            req = urllib.request.Request(self.base + path, data=json.dumps(obj).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)

        def state(self):
            return self.get("/test/state")

        def complete(self, body):
            try:
                return self.post("/v1/chat/completions", body)
            except urllib.error.HTTPError as e:
                err = json.load(e)["error"]
                raise HTTPError(err["code"], err["message"], err["type"]) from None

        @property
        def last(self):
            return self.get("/test/last")

        @property
        def restarts(self):
            return self.state()["restarts"]

        @property
        def info(self):
            return self.state()["info"]

    def serve_http(srv):
        return srv.port, lambda: None
