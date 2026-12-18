#!/usr/bin/env python3
"""Streaming check of the OpenAI server on the real engine (stdlib only).

  stream_check.py --model SNAPSHOT_DIR [--exe build/eryth] [--ctx auto]
                  [--gen 400] [--out DIR]

Starts `eryth server` (this build) on a free port, then (all greedy, temperature 0):
  1. thinking off, a fresh ~2k-token prompt, streamed: time to first token (cold: includes the prefill), client-side
     tokens/s while streaming; the same request non-streamed (text must be equal, decode tok/s compared); streamed
     again (prompt cached: time to first token without prefill)
  2. thinking on: streamed reasoning_content + content equal the non-streamed message
  3. a tool call: the streamed tool_calls delta equals the non-streamed call, no markup in content
  4. disconnect: a long streamed answer, the client closes after a few deltas; generation stops (stats row
     cancelled=client, few tokens), and the next request in that conversation works
Prints one JSON row (kind stream_check) for tools/bench.sh. Server and engine logs go to --out (default
.scratch/stream_check).
"""
import argparse
import http.client
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a text file and return its contents.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "file path"}},
                   "required": ["path"]}}}]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Client:
    def __init__(self, port):
        self.port = port

    def plain(self, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1800)
        c.request("POST", "/v1/chat/completions", json.dumps({**body, "stream": False}),
                  {"Content-Type": "application/json"})
        r = json.load(c.getresponse())
        c.close()
        return r

    def stream(self, body, close_after=None):
        """-> dict: message (merged deltas), finish, usage, timings, t_first (ms from send to the first
        content/reasoning/tool delta), t_last, n_deltas."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1800)
        t0 = time.perf_counter()
        c.request("POST", "/v1/chat/completions",
                  json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}),
                  {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {r.read()[:300]!r}")
        msg, out = {"role": "assistant", "content": ""}, {"n_deltas": 0, "t_first": None, "t_last": None}
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                break
            ch = json.loads(line[6:])
            if "timings" in ch:
                out["timings"] = ch["timings"]
            if ch.get("usage"):
                out["usage"] = ch["usage"]
            if not ch.get("choices"):
                continue
            d, fin = ch["choices"][0]["delta"], ch["choices"][0]["finish_reason"]
            if fin:
                out["finish"] = fin
            got = False
            for k in ("content", "reasoning_content"):
                if d.get(k) and "role" not in d:
                    msg[k] = msg.get(k, "") + d[k]
                    got = True
            for tc in d.get("tool_calls", []):
                msg.setdefault("tool_calls", []).append({k: v for k, v in tc.items() if k != "index"})
                got = True
            if got:
                now = (time.perf_counter() - t0) * 1e3
                out["t_first"] = out["t_first"] or now
                out["t_last"] = now
                out["n_deltas"] += 1
                if close_after and out["n_deltas"] >= close_after:
                    c.sock.shutdown(socket.SHUT_RDWR)
                    c.close()
                    out["message"] = msg
                    return out
        c.close()
        out["message"] = msg
        return out


def same_msg(a, b):
    norm = lambda m: {"content": m.get("content") or "", "reasoning_content": m.get("reasoning_content") or "",
                      "tool_calls": [c["function"] for c in m.get("tool_calls") or []]}
    return norm(a) == norm(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--exe", default=os.path.join(ROOT, "build", "eryth"))
    ap.add_argument("--ctx", default="auto")
    ap.add_argument("--gen", type=int, default=400)
    ap.add_argument("--out", default=os.path.join(ROOT, ".scratch", "stream_check"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    port = free_port()
    stats = os.path.join(a.out, "stats.jsonl")
    open(stats, "w").close()
    srv = subprocess.Popen([a.exe, "server", "--model", a.model, "--ctx", str(a.ctx), "--port", str(port), "--stats-log", stats,
                            "--engine-log", os.path.join(a.out, "engine.log"), "--log-requests"],
                           stderr=open(os.path.join(a.out, "server.log"), "w"))
    res, checks = {}, {}

    def check(name, cond, detail=""):
        checks[name] = bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", file=sys.stderr)

    try:
        t_load = time.time()
        while True:
            if srv.poll() is not None:
                sys.exit(f"server exited {srv.returncode}, see {a.out}/server.log")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                    health = json.load(r)
                    break
            except OSError:
                time.sleep(1)
        res["load_s"] = round(time.time() - t_load, 1)
        res["engine_info"] = health["engine"]
        cl = Client(port)
        cl.plain({"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8, "temperature": 0,
                  "chat_template_kwargs": {"enable_thinking": False}})            # warm-up

        # 1. thinking off: TTFT cold/cached, speed, equality
        doc = open(os.path.join(ROOT, "docs", "protocol.md")).read() * 2
        q = {"messages": [{"role": "user", "content": doc + "\n\nExplain this protocol in detail, section by section."}],
             "max_tokens": a.gen, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        s1 = cl.stream(q)
        p1 = cl.plain(q)
        s2 = cl.stream(q)
        n = p1["usage"]["completion_tokens"]
        res["prompt_tokens"] = p1["usage"]["prompt_tokens"]
        res["gen_n"] = n
        res["ttft_cold_ms"] = round(s1["t_first"], 1)
        res["ttft_cold_prefill_ms"] = round(s1["timings"]["prompt_ms"], 1)
        res["ttft_cold_prompt_n"] = s1["timings"]["prompt_n"]
        res["ttft_cached_ms"] = round(s2["t_first"], 1)
        res["ttft_server_ms"] = [s1["timings"]["ttft_ms"], s2["timings"]["ttft_ms"]]
        res["plain_decode_tps"] = round(p1["timings"]["predicted_per_second"], 2)
        res["stream_decode_tps"] = [round(s["timings"]["predicted_per_second"], 2) for s in (s1, s2)]
        res["stream_client_tps"] = [round((s["usage"]["completion_tokens"] - 1) / ((s["t_last"] - s["t_first"]) / 1e3), 2)
                                    for s in (s1, s2)]
        res["stream_deltas"] = s2["n_deltas"]
        res["plain_wall_ms"] = p1["timings"]["wall_ms"]
        res["stream_wall_ms"] = [s1["timings"]["wall_ms"], s2["timings"]["wall_ms"]]
        check("stream_text_equals_plain", same_msg(s1["message"], p1["choices"][0]["message"])
              and same_msg(s2["message"], p1["choices"][0]["message"]), f"{n} tokens, {len(p1['choices'][0]['message']['content'])} chars")
        check("stream_finish_and_usage", s1["finish"] == p1["choices"][0]["finish_reason"]
              and s1["usage"]["completion_tokens"] == n)
        print(f"[INFO] prompt {res['prompt_tokens']} tok: TTFT cold {res['ttft_cold_ms']} ms (prefill "
              f"{res['ttft_cold_prefill_ms']} ms), cached {res['ttft_cached_ms']} ms; decode plain "
              f"{res['plain_decode_tps']} tok/s, streamed {res['stream_decode_tps']} (client {res['stream_client_tps']})",
              file=sys.stderr)

        # 2. thinking on
        q2 = {"messages": [{"role": "user", "content": "Is 391 a prime number? Answer briefly."}], "max_tokens": 1500,
              "temperature": 0, "reasoning_effort": "low"}
        p2, s3 = cl.plain(q2), cl.stream(q2)
        check("stream_reasoning_equals_plain", same_msg(s3["message"], p2["choices"][0]["message"])
              and bool(s3["message"].get("reasoning_content")),
              f"reasoning {len(s3['message'].get('reasoning_content') or '')} chars, content "
              f"{s3['message']['content'][:60]!r}, finish {s3.get('finish')}")

        # 3. tool call
        q3 = {"messages": [{"role": "user", "content": "Read the file notes/todo.txt and tell me what is in it."}],
              "tools": TOOLS, "max_tokens": 1500, "temperature": 0, "reasoning_effort": "low"}
        p3, s4 = cl.plain(q3), cl.stream(q3)
        calls = s4["message"].get("tool_calls") or []
        check("stream_tool_call_equals_plain", same_msg(s4["message"], p3["choices"][0]["message"]) and calls
              and s4.get("finish") == "tool_calls" and "<tool_call>" not in s4["message"]["content"],
              f"{[c['function'] for c in calls]}")

        # 4. disconnect mid-stream
        q4 = {"messages": [{"role": "user", "content": "Write a long story about a lighthouse keeper."}],
              "max_tokens": 4000, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        cl.stream(q4, close_after=10)
        time.sleep(1.0)
        q5 = {"messages": q4["messages"] + [{"role": "assistant", "content": "Once upon a time."},
                                            {"role": "user", "content": "Now summarize it in one line."}],
              "max_tokens": 64, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        p5 = cl.plain(q5)
        rows = [json.loads(x) for x in open(stats)]
        cut = [r for r in rows if r.get("cancelled") == "client"]
        res["disconnect_tokens"] = cut[-1]["completion_tokens"] if cut else None
        check("disconnect_stops_generation", cut and cut[-1]["completion_tokens"] < 100,
              f"generated {res['disconnect_tokens']} of max 4000 before stopping")
        check("after_disconnect_next_request", p5["choices"][0]["finish_reason"] in ("stop", "length")
              and p5["usage"]["completion_tokens"] > 0, f"cache {p5['timings']['cache_source']} "
              f"cache_n {p5['timings']['cache_n']}")
    finally:
        srv.terminate()
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            srv.kill()
    ok = all(checks.values())
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kind": "stream_check", "machine": socket.gethostname(),
           "engine": a.exe, "ctx": a.ctx, "ok": ok, "checks": checks, **res}
    print(json.dumps(row))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
