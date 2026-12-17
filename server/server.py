#!/usr/bin/env python3
"""OpenAI-compatible chat server for the eryth Metal engine (Qwen4-35B-A3B).

    .venv/bin/python server.py --model <snapshot dir> --engine <path to eryth> --ctx 262144 --port 8104

Endpoints: POST /v1/chat/completions (stream=true: server-sent events, one chunk per decoded piece of text),
GET /v1/models, GET /health (503 until the engine has loaded, like llama-server).

Streaming follows OpenAI's chunk format: a role chunk, then `reasoning_content` deltas while the model thinks,
`content` deltas, and each tool call as one `tool_calls` delta once its `</tool_call>` arrived (tool-call markup is
never sent as content); then a chunk with finish_reason, with stream_options.include_usage a chunk with empty
choices and `usage`, llama-server-style `timings` on the last chunk, and `data: [DONE]`. Text is detokenized
incrementally without splitting UTF-8 characters and held back while it could still become a stop string or a tag;
the deltas add up to the non-streaming answer. A client that disconnects stops generation at the next token (the
engine's `cancel`); the engine keeps every token it generated and the server knows them, so its cache bookkeeping
stays in step. The HTTP 200 and SSE headers go out with the first generated token (or the final reply), so any error
before that is a plain JSON error with its status. Token-by-token streaming needs an engine with protocol v1 (token
events); with an older engine the whole answer is sent at the end and `ttft_ms`/`stream_per_second` are null
(`engine_streamed` false).

Stop strings cut the text at the match that completes first (qwen4chat.find_stop, the same in both modes) and stop
the engine there (a streamed generate and `cancel`, also for non-streaming requests). usage.completion_tokens counts
the tokens up to the one that completed the stop string; timings.predicted_n counts what the engine computed.

Tool calls are only parsed when the request has tools (and tool_choice is not "none"), name a declared tool, are
complete and have object arguments; anything else stays content.

Sampling fields are checked before queueing: a malformed value is HTTP 400. null means "not set" (the default; a
random seed for seed).

The server owns the chat template, tokenization, reasoning/tool-call parsing and the prompt cache; the engine
(PROTOCOL.md) only sees token ids. Requests run one at a time, in arrival order.
Replies carry llama-server-style `timings` (prompt_n = tokens prefilled for this request, prompt_ms, predicted_n,
predicted_ms, cache_n) measured by the engine around GPU work, plus server-side extras (render_ms, tokenize_ms,
cache_ms, wall_ms, cache source).
"""
import argparse
import json
import math
import queue
import random
import select
import shlex
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engine import Engine, EngineDied, EngineError, PromptCache
from qwen4chat import (ChatFormat, IncrementalDecoder, StreamParser, TemplateError, find_stop, normalize_messages,
                       parse_output, stop_list, template_kwargs, thinking_on)

MAX_BODY = 64 << 20       # request body bytes (a 1M-token prompt is ~4-8 MB of JSON)
MAX_BACKLOG = 1 << 16     # SSE deltas waiting for a client that does not read: beyond this, generation stops


class HTTPError(Exception):
    def __init__(self, code, message, etype="invalid_request_error"):
        super().__init__(message)
        self.code, self.message, self.etype = code, message, etype


class ClientGone(Exception):
    """The streaming client disconnected before generation started."""


class Stream:
    """One streaming request on the worker side: engine token events -> text pieces -> OpenAI deltas, put on `q`
    for the HTTP handler as ("start", info), ("delta", delta) items (the worker then puts ("end", resp) or
    ("error", exc)). "start" goes out with the first generated token (or before the final reply), so the handler
    commits the 200 only then. `cancel` is set by the handler when the client goes away. With q None it only
    watches for stop strings (a non-streaming request with `stop`): nothing is sent."""

    def __init__(self, fmt, q, cancel, thinking, tools, stop):
        self.fmt, self.q, self.cancel = fmt, q, cancel
        self.stop_ids = set(fmt.stop_ids)
        self.dec = IncrementalDecoder(fmt)
        self.parser = StreamParser(thinking, tools, stop)
        self.id = "chatcmpl-" + uuid.uuid4().hex[:24]
        self.created = int(time.time())
        self.text = ""            # everything decoded (before any stop-string cut)
        self.n_ids = 0            # generated ids seen (events and catch-up), the stop token included
        self.n_emitted = 0        # ids up to the stop token or the one that completed a stop string
        self.n_events = 0         # token events from the engine (0: it does not stream)
        self.n_event_ids = 0      # ids that came in token events
        self.ended = False        # a stop token arrived: nothing after it is text
        self.started = False
        self.backlog = False      # the client stopped reading: generation was stopped
        self.t_first = None       # first token event (time.time())
        self.n_deltas = 0

    def start(self):
        if not self.started and self.q is not None:
            self.started = True
            self.q.put(("start", {"id": self.id, "created": self.created}))

    def put(self, deltas):
        if self.q is None or not deltas:
            return
        self.start()
        for d in deltas:
            self.n_deltas += 1
            self.q.put(("delta", d))
        if self.q.qsize() > MAX_BACKLOG and not self.backlog:
            log(f"stream: client not reading ({self.q.qsize()} deltas waiting), stopping generation")
            self.backlog = True

    def add(self, ids, event=True):
        self.n_ids += len(ids)
        if event and ids:
            self.n_events += 1
            self.n_event_ids += len(ids)
            if self.t_first is None:
                self.t_first = time.time()
                self.start()
        for t in ids:                         # one id at a time: n_emitted knows which token completed a stop
            if self.ended or self.parser.stopped:
                return
            self.n_emitted += 1
            if t in self.stop_ids:
                self.ended = True
                return
            piece = self.dec.add([t])
            if piece:
                self.text += piece
                self.put(self.parser.feed(piece))

    def on_event(self, ev):
        """Engine event -> True to stop generation (client gone or not reading, or a stop string was hit)."""
        if ev.get("event") == "token":
            self.add(ev.get("ids") or [])
        return (self.cancel is not None and self.cancel.is_set()) or self.backlog or self.parser.stopped

    def finish(self, gen_ids, out_ids, finished):
        """The engine's reply is in: catch up on ids no event carried (an engine without streaming), flush the held
        text and check it against a full decode. Returns (out_text, reasoning, content, calls, stopped_on_str)."""
        if self.n_ids < len(gen_ids):
            self.add(list(gen_ids[self.n_ids:]), event=False)
        if not self.parser.stopped:
            piece = self.dec.flush()
            self.text += piece
            self.put(self.parser.feed(piece))
            full = self.fmt.decode(out_ids)
            if full != self.text:  # the pieces must add up to the full decode; if not, the full decode wins
                log(f"stream: incremental text differs from the full decode ({len(self.text)} vs {len(full)} chars)")
                if full.startswith(self.text):
                    self.put(self.parser.feed(full[len(self.text):]))
                self.text = full
        p = self.parser
        self.put(p.finish(finished))
        return p.raw, (p.reasoning if p.thinking else None), p.content, p.calls, p.stopped


def _number(body, k, lo=None, hi=None, integer=False):
    """body[k] checked: None when absent or null, else a finite number (an int if `integer`) in [lo, hi]."""
    v = body.get(k)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise HTTPError(400, f"{k} must be {'an integer' if integer else 'a number'}, got {json.dumps(v)[:60]}")
    if integer:
        if isinstance(v, float) and not v.is_integer():
            raise HTTPError(400, f"{k} must be an integer, got {v}")
        v = int(v)
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        rng = f"between {lo} and {hi}" if hi is not None else f"at least {lo}"
        raise HTTPError(400, f"{k} must be {rng}, got {v}")
    return v


class Server:
    def __init__(self, a):
        self.a = a
        self.model_id = a.model_id or Path(a.model).resolve().name
        self.fmt = ChatFormat(a.model)
        extra = (["--kv", str(a.kv)] if getattr(a, "kv", None) else []) + (shlex.split(a.engine_args) if a.engine_args else [])
        self.engine = Engine(shlex.split(a.engine), a.model, a.ctx, log=a.engine_log, extra=extra)
        self.cache = PromptCache(self.engine, keep=a.snapshots, max_bytes=int(a.snapshot_gb * 1e9),
                                 cache_generated=getattr(a, "cache_generated", False))
        self.max_queue = getattr(a, "max_queue", 64)
        self.ready = False
        self.info = {}
        self.engine_streams = None          # protocol v1 token events: True/False from info, None = not known yet
        self.restarts = 0
        self.jobs = queue.Queue()
        self.stats_log = open(a.stats_log, "a") if a.stats_log else None
        self.last = {}                      # last request's internals (tests)

    # ---- engine lifecycle ----
    def start_engine(self):
        self.ready = False
        self.engine.start()
        self.cache.clear()
        self.info = self.engine.call("info")          # answers once the model is loaded
        self.ctx = int(self.info["ctx"])
        # capabilities: "stream" (or "protocol" >= 1) says whether generate sends token events; an engine that says
        # neither is found out at its first streamed generate
        caps = self.info.get("stream")
        if caps is None and self.info.get("protocol") is not None:
            caps = int(self.info["protocol"]) >= 1
        self.engine_streams = caps if caps is None else bool(caps)
        for name in self.info.get("snapshots") or []:  # a fresh engine has none; don't trust leftovers
            self.engine.call("drop", name=name)
        self.engine.call("reset")
        self.ready = True
        log(f"engine ready: {json.dumps(self.info)}")

    def restart_engine(self):
        self.restarts += 1
        log(f"engine died, restarting (restart {self.restarts})")
        self.engine.stop()
        self.start_engine()

    def worker(self):
        while True:
            body, box, done, st = self.jobs.get()
            if st is not None:                    # streaming: results go to the handler's queue
                q, cancel = st
                try:
                    if cancel.is_set():
                        raise ClientGone()        # gone while queued
                    q.put(("end", self.complete(body, stream=st)))
                except Exception as e:  # noqa: BLE001 - reported to the client
                    q.put(("error", e))
                continue
            try:
                box["result"] = self.complete(body)
            except Exception as e:  # noqa: BLE001 - reported to the client
                box["error"] = e
            finally:
                done.set()

    def submit(self, body):
        box, done = {}, threading.Event()
        self.jobs.put((body, box, done, None))
        done.wait()
        if "error" in box:
            raise box["error"]
        return box["result"]

    def submit_stream(self, body):
        """Queue a streaming request; returns (queue of items, cancel event), see Stream."""
        st = (queue.Queue(), threading.Event())
        self.jobs.put((body, None, None, st))
        return st

    # ---- one request ----
    def sampling(self, body):
        """The request's sampling fields, checked (HTTPError 400). null = not set: the model's generation_config
        default, a random seed."""
        g = self.fmt.gen_config

        def pick(k, dflt, **kw):
            v = _number(body, k, **kw)
            return dflt if v is None else v
        s = {"temperature": float(pick("temperature", g.get("temperature", 1.0), lo=0)),
             "top_p": float(pick("top_p", g.get("top_p", 1.0), lo=0, hi=1)),
             "top_k": max(0, pick("top_k", g.get("top_k", 0), lo=-1, integer=True)),   # 0 and -1: off
             "min_p": float(pick("min_p", 0.0, lo=0, hi=1))}
        seed = _number(body, "seed", integer=True)
        s["seed"] = random.randrange(2**31) if seed is None else seed % (1 << 53)  # the engine reads a JSON double
        if self.a.spec:
            s["spec"] = self.a.spec
        return s

    def check(self, body):
        """Everything about a request that can be checked without the engine (HTTPError 400); run before queueing
        and again in complete(). -> (sampling, requested max tokens or None, stop strings)."""
        key = "max_completion_tokens" if body.get("max_completion_tokens") is not None else "max_tokens"
        req_max = _number(body, key, lo=-1, integer=True)
        if req_max == 0:
            raise HTTPError(400, f"{key} must be at least 1 (or -1 for no limit), got 0")
        stop = body.get("stop")
        if stop is not None and not isinstance(stop, str) and not (
                isinstance(stop, list) and all(isinstance(x, str) for x in stop)):
            raise HTTPError(400, "stop must be a string or a list of strings")
        kw = body.get("chat_template_kwargs")
        if kw is not None and not isinstance(kw, dict):
            raise HTTPError(400, "chat_template_kwargs must be an object")
        return self.sampling(body), (None if req_max in (None, -1) else req_max), stop_list(stop)

    def complete(self, body, stream=None):
        """One chat completion. stream: (queue, cancel event) from submit_stream, or None."""
        if not self.ready:
            raise HTTPError(503, "Loading model", "unavailable_error")
        t_start = time.time()
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise HTTPError(400, "messages must be a non-empty list")
        samp, req_max, stops = self.check(body)
        tools = body.get("tools") or None
        if body.get("tool_choice") == "none":  # the model sees no tools and no output becomes a tool call
            tools = None
        kw = template_kwargs(body)
        try:
            text = self.fmt.render(normalize_messages(msgs), tools=tools, add_generation_prompt=True, **kw)
        except TemplateError as e:
            raise HTTPError(400, str(e)) from e
        t_render = time.time()
        prompt = self.fmt.encode(text)
        t_tok = time.time()
        if len(prompt) >= self.ctx:
            # llama-server's wording, so clients that detect context overflow there detect it here
            raise HTTPError(400, f"the request exceeds the available context size ({len(prompt)} tokens, "
                                 f"n_ctx {self.ctx}), try increasing it", "exceed_context_size_error")
        room = self.ctx - len(prompt)
        max_tokens = room if req_max is None else min(req_max, room)
        st = None
        if stream is not None:
            st = Stream(self.fmt, *stream, thinking_on(kw), tools, stops)
        elif stops and self.engine_streams is not False:
            # non-streaming with stop strings: stream from the engine anyway, to stop it at the stop string
            st = Stream(self.fmt, None, None, thinking_on(kw), tools, stops)
        for attempt in (0, 1):
            try:
                load = self.cache.load(prompt)
                if st is None:
                    gen = self.engine.call("generate", max_tokens=max_tokens, stop_ids=self.fmt.stop_ids, **samp)
                else:
                    if st.cancel is not None and st.cancel.is_set():  # gone during prefill: the state is the prompt
                        raise ClientGone()
                    gen = self.engine.call_stream("generate", st.on_event, max_tokens=max_tokens,
                                                  stop_ids=self.fmt.stop_ids, stream=True, **samp)
                break
            except EngineDied:
                self.restart_engine()
                if attempt or (st and st.n_ids):  # tokens already went out: cannot start over
                    raise
            except EngineError as e:  # e.g. a snapshot the engine no longer has: start clean once
                log(f"engine error, retrying from an empty state: {e}")
                self.cache.clear(drop=True)
                if attempt or (st and st.n_ids):
                    raise
        self.cache.generated(gen["ids"], gen.get("n_tokens"))
        if gen.get("event_error") is not None:
            raise gen["event_error"]
        ids = list(gen["ids"])
        hit_stop = bool(ids) and ids[-1] in self.fmt.stop_ids
        out_ids = ids[:-1] if hit_stop else ids
        if st is not None and ids and st.n_events == 0 and self.engine_streams is not False:
            log("engine sent no token events: it does not stream (protocol v0); answers are sent whole")
            self.engine_streams = False
        n_emitted = len(ids)
        if stream is None:
            out_text = self.fmt.decode(out_ids)
            j = find_stop(out_text, stops)
            stopped_on_str = j >= 0
            if stopped_on_str:
                out_text = out_text[:j]
                if st is None:                    # find the token that completed the stop string
                    st = Stream(self.fmt, None, None, thinking_on(kw), tools, stops)
                st.add(ids[st.n_ids:], event=False)
                n_emitted = st.n_emitted
            finished = gen.get("finish") == "stop" or hit_stop or stopped_on_str
            reasoning, content, calls = parse_output(out_text, thinking_on(kw), tools, finished=finished)
        else:
            out_text, reasoning, content, calls, stopped_on_str = st.finish(ids, out_ids, gen.get("finish") == "stop"
                                                                            or hit_stop)
            finished = gen.get("finish") == "stop" or hit_stop or stopped_on_str
            n_emitted = st.n_emitted
        finish = "tool_calls" if calls else ("stop" if finished else "length")
        msg = {"role": "assistant", "content": content}
        if reasoning is not None:
            msg["reasoning_content"] = reasoning
        if calls:
            msg["tool_calls"] = calls
        wall_ms = (time.time() - t_start) * 1000
        pn, pms = load["prompt_n"], float(load["prompt_ms"])
        dn, dms = int(gen.get("predicted_n", len(ids))), float(gen.get("predicted_ms", 0.0))
        timings = {"cache_n": load["cache_n"], "prompt_n": pn, "prompt_ms": pms,
                   "prompt_per_token_ms": pms / pn if pn else 0.0, "prompt_per_second": pn / pms * 1000 if pms else 0.0,
                   "predicted_n": dn, "predicted_ms": dms,
                   "predicted_per_token_ms": dms / dn if dn else 0.0,
                   "predicted_per_second": dn / dms * 1000 if dms else 0.0,
                   # server-side extras
                   "cache_source": load["source"], "cache_ms": round(load["cache_ms"], 1),
                   "render_ms": round((t_render - t_start) * 1000, 1), "tokenize_ms": round((t_tok - t_render) * 1000, 1),
                   "snapshot_bytes": self.cache.snapshot_bytes(), "wall_ms": round(wall_ms, 1)}
        if stream is not None:
            # time to the first generated token (request arrival -> its event), and decode speed as the client
            # saw it: tokens after the first over the time since the first. Only from real token events: an engine
            # that does not stream sends everything at the end, which says nothing about either (null).
            timings["engine_streamed"] = st.n_events > 0 or not ids
            timings["ttft_ms"] = round((st.t_first - t_start) * 1000, 1) if st.t_first else None
            t_end = time.time()
            timings["stream_per_second"] = (round((st.n_event_ids - 1) / (t_end - st.t_first), 2)
                                            if st.t_first and st.n_event_ids > 1 and t_end > st.t_first else None)
            timings["stream_deltas"] = st.n_deltas
        if gen.get("cancelled"):
            timings["cancelled"] = ("stop_string" if stopped_on_str else
                                    "backlog" if st is not None and st.backlog else "client")
        if n_emitted != len(ids):
            timings["discarded_n"] = len(ids) - n_emitted   # computed after the stop string, not part of the answer
        if st is not None:
            st.start()                            # nothing streamed (no token): the 200 goes out with the reply
        resp = {"id": st.id if st else "chatcmpl-" + uuid.uuid4().hex[:24], "object": "chat.completion",
                "created": st.created if st else int(time.time()),
                "model": self.model_id, "system_fingerprint": "eryth",
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": len(prompt), "completion_tokens": n_emitted,
                          "total_tokens": len(prompt) + n_emitted,
                          "prompt_tokens_details": {"cached_tokens": load["cache_n"]}},
                "timings": timings}
        self.last = {"prompt_ids": prompt, "prompt_text": text, "gen": gen, "load": load, "out_text": out_text}
        row = {"t": round(time.time(), 2), "prompt_tokens": len(prompt), "completion_tokens": n_emitted,
               "finish": finish, "tool_calls": len(calls), **{k: v for k, v in timings.items()}}
        if self.stats_log:
            self.stats_log.write(json.dumps(row) + "\n")
            self.stats_log.flush()
        log(f"req prompt={len(prompt)} cache={load['cache_n']}({load['source']}) prefill={pn} "
            f"{timings['prompt_per_second']:.0f}t/s gen={dn} {timings['predicted_per_second']:.1f}t/s "
            f"finish={finish} wall={wall_ms / 1000:.1f}s"
            + (f" stream ttft={timings['ttft_ms']}ms{' cancelled=' + timings['cancelled'] if 'cancelled' in timings else ''}"
               if stream is not None else ""))
        return resp


def log(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", file=sys.stderr, flush=True)


def make_handler(srv):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quiet: the server logs one line per completion
            pass

        def send_json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def send_error_json(self, code, message, etype):
            self.send_json(code, {"error": {"code": code, "message": message, "type": etype}})

        def do_GET(self):
            if self.path == "/health":
                if srv.ready:
                    t = srv.cache.totals
                    self.send_json(200, {"status": "ok", "engine": srv.info, "restarts": srv.restarts,
                                         "queue": srv.jobs.qsize(), "cache": {**t, "snapshots": len(srv.cache.snaps),
                                                                               "snapshot_bytes": srv.cache.snapshot_bytes()}})
                else:
                    self.send_error_json(503, "Loading model", "unavailable_error")
            elif self.path in ("/v1/models", "/models"):
                self.send_json(200, {"object": "list", "data": [{
                    "id": srv.model_id, "object": "model", "created": int(time.time()), "owned_by": "eryth",
                    "meta": {"n_ctx": getattr(srv, "ctx", None), "bits": srv.info.get("bits"), "kv_bits": srv.info.get("kv_bits"),
                             "vocab": srv.info.get("vocab")}}]})
            else:
                self.send_error_json(404, "not found", "not_found_error")

        def do_POST(self):
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                return self.send_error_json(404, "not found", "not_found_error")
            try:
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = -1
                if n < 0:
                    self.close_connection = True
                    raise HTTPError(400, "bad Content-Length")
                if n > MAX_BODY:
                    self.close_connection = True     # the body is not read
                    raise HTTPError(413, f"request body too large ({n} bytes, at most {MAX_BODY})")
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise HTTPError(400, "request body must be a JSON object")
                if srv.ready:
                    srv.check(body)                  # malformed fields: 400 now, not after waiting in the queue
                if srv.jobs.qsize() >= srv.max_queue:
                    raise HTTPError(503, f"server busy: {srv.jobs.qsize()} requests queued", "unavailable_error")
                if body.get("stream"):
                    return self.send_stream(body)
                resp = srv.submit(body)
            except json.JSONDecodeError as e:
                return self.send_error_json(400, f"invalid JSON: {e}", "invalid_request_error")
            except HTTPError as e:
                return self.send_error_json(e.code, e.message, e.etype)
            except Exception as e:  # noqa: BLE001
                log(f"request failed: {type(e).__name__}: {e}")
                return self.send_error_json(500, f"{type(e).__name__}: {e}", "server_error")
            self.send_json(200, resp)

        def error_of(self, e):
            if isinstance(e, HTTPError):
                return e.code, e.message, e.etype
            log(f"request failed: {type(e).__name__}: {e}")
            return 500, f"{type(e).__name__}: {e}", "server_error"

        def client_gone(self):
            """The client closed the connection (readable with nothing to read). Polled between items, so a
            disconnect is seen even while nothing is being written (prefill, a tool call being buffered)."""
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except (OSError, ValueError):
                return True

        def write_chunk(self, data):
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))

        def send_stream(self, body):
            """Server-sent events while the worker generates (see Stream). Errors before the first token are
            plain JSON errors with their status; later ones an `error` event before [DONE]."""
            q, cancel = srv.submit_stream(body)
            while True:                              # queued and prefilling: wait for start (or an error)
                try:
                    kind, val = q.get(timeout=0.25)
                    break
                except queue.Empty:
                    if self.client_gone():
                        cancel.set()
                        self.close_connection = True
                        return
            if kind == "error":
                return self.send_error_json(*self.error_of(val))
            include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
            base = {"id": val["id"], "object": "chat.completion.chunk", "created": val["created"],
                    "model": srv.model_id, "system_fingerprint": "eryth"}

            def event(obj):
                self.write_chunk(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

            def chunk(delta, finish=None):
                return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                event(chunk({"role": "assistant", "content": ""}))
                while True:
                    try:
                        kind, val = q.get(timeout=0.25)
                    except queue.Empty:
                        kind = None
                    if self.client_gone():
                        raise ConnectionResetError("client closed the stream")
                    if kind == "delta":
                        event(chunk(val))
                    elif kind == "end":
                        last = [chunk({}, val["choices"][0]["finish_reason"])]
                        if include_usage:
                            last.append({**base, "choices": [], "usage": val["usage"]})
                        last[-1]["timings"] = val["timings"]
                        for c in last:
                            event(c)
                        break
                    elif kind == "error":
                        code, msg, etype = self.error_of(val)
                        event({"error": {"code": code, "message": msg, "type": etype}})
                        break
                self.write_chunk(b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
            except OSError:                           # client gone: stop generation, drop the connection
                cancel.set()
                self.close_connection = True

    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model snapshot dir (chat_template.jinja, tokenizer.json, weights)")
    ap.add_argument("--engine", default=str(Path(__file__).resolve().parent.parent / "build" / "eryth"),
                    help="engine command (shell words); 'serve --model M --ctx N' is appended. Default ../build/eryth")
    ap.add_argument("--engine-args", default="", help="extra engine args after --ctx (shell words)")
    ap.add_argument("--engine-log", help="append engine stderr here (default: our stderr)")
    ap.add_argument("--ctx", default="auto",
                    help="engine KV context in tokens, or auto (eryth: native 1M capped by the GPU working set)")
    ap.add_argument("--kv", type=int, choices=(8, 16),
                    help="engine KV cache bits: 16 = bf16 (engine default), 8 = q8_0 (~42%% fewer bytes/token, longer ctx auto)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8104)
    ap.add_argument("--model-id", help="id reported by /v1/models (default: the model dir name)")
    ap.add_argument("--snapshots", type=int, default=4, help="prompt snapshots kept (newest K)")
    ap.add_argument("--snapshot-gb", type=float, default=0, help="also evict snapshots beyond this many GB (0 = off)")
    ap.add_argument("--spec", type=int, default=0, help="prompt-lookup draft length passed to generate (0 = off)")
    ap.add_argument("--stats-log", help="append one JSON line per request (timings, cache) here")
    ap.add_argument("--cache-generated", action="store_true",
                    help="also reuse the engine state holding a reply's generated tokens for the next turn (faster "
                         "agent turns, but NOT exact: decode and prefill arithmetic differ, so the next answer can "
                         "differ from a fresh engine's); default: exact caching, prompts only")
    ap.add_argument("--max-queue", type=int, default=64, help="requests waiting beyond this get HTTP 503")
    a = ap.parse_args(argv)

    srv = Server(a)
    httpd = ThreadingHTTPServer((a.host, a.port), make_handler(srv))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    log(f"listening on http://{a.host}:{a.port} (loading engine: {' '.join(srv.engine.cmd)})")
    try:
        srv.start_engine()
    except Exception as e:  # noqa: BLE001
        log(f"engine failed to start: {e}")
        srv.engine.stop()
        sys.exit(1)
    try:
        srv.worker()
    except KeyboardInterrupt:
        pass
    finally:
        srv.engine.stop()
        httpd.shutdown()


if __name__ == "__main__":
    main()
