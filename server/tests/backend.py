"""The eryth binary under test, as the Python interface the test files use (black-box: nothing is imported from it).

    ERYTH_BIN=<eryth binary>     default: ../../build/eryth (./build.sh)

The chat formatting (render, encode, normalize_messages, parse_output, IncrementalDecoder, StreamParser) goes
through `eryth server --harness` (JSON lines on stdin/stdout); Server runs `eryth server --test-hooks` as a process
and reads its internals (last request, cache, engine) over HTTP.
"""
import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from util import MODEL_DIR, SERVER

BIN = os.environ.get("ERYTH_BIN") or str(SERVER.parent / "build" / "eryth")
if not os.access(BIN, os.X_OK):
    raise SystemExit(f"no eryth binary at {BIN}: run ./build.sh or set ERYTH_BIN")


SERVER_CMD = [BIN, "server"]


class TemplateError(ValueError):
    pass


class EngineError(RuntimeError):
    pass


class _Harness:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.proc = None
        self.lock = threading.Lock()

    def __call__(self, op, **fields):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self.proc = subprocess.Popen([BIN, "server", "--harness", "--model", str(self.model_dir)],
                                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            self.proc.stdin.write(json.dumps({"op": op, **fields}) + "\n")
            self.proc.stdin.flush()
            r = json.loads(self.proc.stdout.readline())
        if "error" in r:
            raise (TemplateError if r.get("kind") == "TemplateError" else RuntimeError)(r["error"])
        return r


_harnesses = {}


def harness_for(model_dir):
    """One harness process per model directory."""
    key = str(Path(model_dir).resolve())
    if key not in _harnesses:
        _harnesses[key] = _Harness(model_dir)
    return _harnesses[key]


harness = harness_for(MODEL_DIR)


def _dialect(dialect):
    """The ops that depend on the chat format take an explicit dialect ("qwen" or "glimmer"); default: Qwen4."""
    return {} if dialect is None else {"dialect": dialect}


class ChatFormat:
    def __init__(self, model_dir):
        self.h = harness_for(model_dir)
        info = self.h("info")
        self.stop_ids, self.im_end, self.dialect = info["stop_ids"], info["im_end"], info["dialect"]

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        return self.h("render", messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                      kwargs=kwargs)["text"]

    def encode(self, text):
        return self.h("encode", text=text)["ids"]

    def decode(self, ids):
        return self.h("decode", ids=list(ids))["text"]


def normalize_messages(messages, dialect=None):
    return harness("normalize", messages=messages, **_dialect(dialect))["messages"]


def template_kwargs(body, dialect=None):
    return harness("template_kwargs", body=body, **_dialect(dialect))["kwargs"]


def thinking_on(kwargs):
    return harness("thinking_on", kwargs=kwargs)["on"]


def find_stop(text, stops, start=0):
    return harness("find_stop", text=text, stops=stops, start=start)["index"]


def parse_output(text, thinking, tools=None, finished=True, dialect=None):
    r = harness("parse", text=text, thinking=thinking, tools=tools, finished=finished, **_dialect(dialect))
    return r["reasoning"], r["content"], r["calls"]


class IncrementalDecoder:
    def __init__(self, fmt):
        self.hh = getattr(fmt, "h", harness)  # the harness of fmt's model
        self.h = self.hh("dec_new")["h"]

    def add(self, ids):
        return self.hh("dec_add", h=self.h, ids=list(ids))["piece"]

    def flush(self):
        return self.hh("dec_flush", h=self.h)["piece"]


class StreamParser:
    def __init__(self, thinking, tools=None, stop=None, dialect=None):
        self.h = harness("parser_new", thinking=thinking, tools=tools, stop=stop, **_dialect(dialect))["h"]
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
    """`eryth server --test-hooks` as a process, with the attributes the tests read (cache, engine, last request)."""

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
               "--snapshots", str(a.snapshots), "--snapshot-gb", str(a.snapshot_gb),
               "--max-queue", str(getattr(a, "max_queue", 64)), "--test-hooks", *getattr(a, "server_args", ())]
        if getattr(a, "cache_generated", False):
            cmd.append("--cache-generated")
        for flag, v in (("--model-id", a.model_id), ("--kv", a.kv), ("--engine-args", a.engine_args or None),
                        ("--engine-log", a.engine_log), ("--stats-log", a.stats_log),
                        ("--spec", a.spec), ("--preset", getattr(a, "preset", None)),
                        ("--dflash", getattr(a, "dflash", None)), ("--mtp", getattr(a, "mtp", None)),
                        ("--mtp-weights", getattr(a, "mtp_weights", None))):
            if v is not None:
                cmd += [flag, str(v)]
        self.proc = subprocess.Popen(cmd, env=dict(os.environ), stderr=getattr(a, "stderr", None) or (
                                     None if os.environ.get("ERYTH_TEST_LOG") else subprocess.DEVNULL))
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
