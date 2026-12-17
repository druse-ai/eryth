#!/usr/bin/env python3
"""OpenAI-compatible chat server for the eryth Metal engine (Qwen4-35B-A3B).

    .venv/bin/python server.py --model <snapshot dir> --engine <path to eryth> --ctx 262144 --port 8104

Endpoints: POST /v1/chat/completions (non-streaming; stream=true gets the whole answer as one SSE chunk),
GET /v1/models, GET /health (503 until the engine has loaded, like llama-server).

The server owns the chat template, tokenization, reasoning/tool-call parsing and the prompt cache; the engine
(PROTOCOL.md) only sees token ids. Requests run one at a time, in arrival order.
Replies carry llama-server-style `timings` (prompt_n = tokens prefilled for this request, prompt_ms, predicted_n,
predicted_ms, cache_n) measured by the engine around GPU work, plus server-side extras (render_ms, tokenize_ms,
cache_ms, wall_ms, cache source).
"""
import argparse
import json
import queue
import random
import shlex
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engine import Engine, EngineDied, EngineError, PromptCache
from qwen4chat import ChatFormat, TemplateError, normalize_messages, parse_output, template_kwargs, thinking_on


class HTTPError(Exception):
    def __init__(self, code, message, etype="invalid_request_error"):
        super().__init__(message)
        self.code, self.message, self.etype = code, message, etype


class Server:
    def __init__(self, a):
        self.a = a
        self.model_id = a.model_id or Path(a.model).resolve().name
        self.fmt = ChatFormat(a.model)
        extra = (["--kv", str(a.kv)] if getattr(a, "kv", None) else []) + (shlex.split(a.engine_args) if a.engine_args else [])
        self.engine = Engine(shlex.split(a.engine), a.model, a.ctx, log=a.engine_log, extra=extra)
        self.cache = PromptCache(self.engine, keep=a.snapshots, max_bytes=int(a.snapshot_gb * 1e9))
        self.ready = False
        self.info = {}
        self.restarts = 0
        self.jobs = queue.Queue()
        self.stats_log = open(a.stats_log, "a") if a.stats_log else None
        self.last = {}                      # last request's internals (tests)

    # ---- engine lifecycle ----
    def start_engine(self):
        self.ready = False
        self.engine.start()
        self.info = self.engine.call("info")          # answers once the model is loaded
        self.ctx = int(self.info["ctx"])
        self.cache.clear()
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
            body, box, done = self.jobs.get()
            try:
                box["result"] = self.complete(body)
            except Exception as e:  # noqa: BLE001 - reported to the client
                box["error"] = e
            finally:
                done.set()

    def submit(self, body):
        box, done = {}, threading.Event()
        self.jobs.put((body, box, done))
        done.wait()
        if "error" in box:
            raise box["error"]
        return box["result"]

    # ---- one request ----
    def sampling(self, body):
        g = self.fmt.gen_config
        s = {"temperature": body.get("temperature", g.get("temperature", 1.0)),
             "top_p": body.get("top_p", g.get("top_p", 1.0)),
             "top_k": body.get("top_k", g.get("top_k", 0)),
             "min_p": body.get("min_p", 0.0),
             "seed": body.get("seed", random.randrange(2**31))}
        for k in ("temperature", "top_p", "min_p"):
            s[k] = float(s[k] if s[k] is not None else 0.0)
        s["top_k"] = int(s["top_k"] or 0)
        s["seed"] = int(s["seed"])
        if self.a.spec:
            s["spec"] = self.a.spec
        return s

    def complete(self, body):
        if not self.ready:
            raise HTTPError(503, "Loading model", "unavailable_error")
        t_start = time.time()
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise HTTPError(400, "messages must be a non-empty list")
        tools = body.get("tools") or None
        if body.get("tool_choice") == "none":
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
        req_max = body.get("max_completion_tokens", body.get("max_tokens"))
        max_tokens = room if req_max is None or int(req_max) < 0 else min(int(req_max), room)
        samp = self.sampling(body)
        for attempt in (0, 1):
            try:
                load = self.cache.load(prompt)
                gen = self.engine.call("generate", max_tokens=max_tokens, stop_ids=self.fmt.stop_ids, **samp)
                break
            except EngineDied:
                self.restart_engine()
                if attempt:
                    raise
            except EngineError as e:  # e.g. a snapshot the engine no longer has: start clean once
                log(f"engine error, retrying from an empty state: {e}")
                self.cache.clear(drop=True)
                if attempt:
                    raise
        self.cache.generated(gen["ids"], gen.get("n_tokens"))
        ids = list(gen["ids"])
        hit_stop = bool(ids) and ids[-1] in self.fmt.stop_ids
        out_ids = ids[:-1] if hit_stop else ids
        out_text = self.fmt.decode(out_ids)
        stops = body.get("stop")
        stopped_on_str = False
        for s in ([stops] if isinstance(stops, str) else stops or []):
            j = out_text.find(s)
            if s and j >= 0:
                out_text, stopped_on_str = out_text[:j], True
        finished = gen.get("finish") == "stop" or hit_stop or stopped_on_str
        reasoning, content, calls = parse_output(out_text, thinking_on(kw), tools, finished=finished)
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
        resp = {"id": "chatcmpl-" + uuid.uuid4().hex[:24], "object": "chat.completion", "created": int(time.time()),
                "model": self.model_id, "system_fingerprint": "eryth",
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(ids),
                          "total_tokens": len(prompt) + len(ids),
                          "prompt_tokens_details": {"cached_tokens": load["cache_n"]}},
                "timings": timings}
        self.last = {"prompt_ids": prompt, "prompt_text": text, "gen": gen, "load": load, "out_text": out_text}
        row = {"t": round(time.time(), 2), "prompt_tokens": len(prompt), "completion_tokens": len(ids),
               "finish": finish, "tool_calls": len(calls), **{k: v for k, v in timings.items()}}
        if self.stats_log:
            self.stats_log.write(json.dumps(row) + "\n")
            self.stats_log.flush()
        log(f"req prompt={len(prompt)} cache={load['cache_n']}({load['source']}) prefill={pn} "
            f"{timings['prompt_per_second']:.0f}t/s gen={dn} {timings['predicted_per_second']:.1f}t/s "
            f"finish={finish} wall={wall_ms / 1000:.1f}s")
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
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise HTTPError(400, "request body must be a JSON object")
                resp = srv.submit(body)
            except json.JSONDecodeError as e:
                return self.send_error_json(400, f"invalid JSON: {e}", "invalid_request_error")
            except HTTPError as e:
                return self.send_error_json(e.code, e.message, e.etype)
            except Exception as e:  # noqa: BLE001
                log(f"request failed: {type(e).__name__}: {e}")
                return self.send_error_json(500, f"{type(e).__name__}: {e}", "server_error")
            if body.get("stream"):
                return self.send_stream(resp)
            self.send_json(200, resp)

        def send_stream(self, resp):
            """v0 'streaming': the finished answer as one delta chunk, then the finish chunk and [DONE]."""
            ch = resp["choices"][0]
            base = {k: resp[k] for k in ("id", "created", "model", "system_fingerprint")}
            base["object"] = "chat.completion.chunk"
            delta = dict(ch["message"])
            if delta.get("tool_calls"):
                delta["tool_calls"] = [{"index": i, **c} for i, c in enumerate(delta["tool_calls"])]
            chunks = [{**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                      {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": ch["finish_reason"]}],
                       "usage": resp["usage"], "timings": resp["timings"]}]
            data = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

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
