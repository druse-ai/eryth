#!/usr/bin/env python3
"""A fixed greedy chat sequence against a running server (stdlib only), to compare two servers on the same engine.

    python3 chat_check.py --url http://127.0.0.1:8105 --out a.jsonl [--against b.jsonl] [--stream]

Requests (temperature 0, fixed seed): a three-turn tool-call session (turn 2 extends the live state, turn 3 adds a
user turn), a thinking-off question and its identical retry (served from a snapshot, nothing prefilled), and with
--stream the first turn again as a stream (merged deltas must equal the non-streamed answer). One row per request:
the message, finish, usage, the server's timings and the client's wall time. --against compares the messages with
another run's rows and prints the per-request server overhead (render_ms + tokenize_ms, and wall_ms minus the
engine's prompt_ms + predicted_ms) side by side.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

TOOLS = json.loads((Path(__file__).parent / "tests" / "tools_leanx.json").read_text())
SYSTEM = ("You are an agent working inside a workspace directory. Use the provided tools to inspect and change "
          "files. When the task is done reply with a short summary and no tool calls.")
GREEDY = {"temperature": 0, "seed": 1, "max_tokens": 1024, "chat_template_kwargs": {"preserve_thinking": True}}


def post(url, body):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        if body.get("stream"):
            chunks = [json.loads(x[6:]) for x in r.read().decode().split("\n\n") if x.startswith("data: {")]
            ms = (time.time() - t0) * 1000
            msg, finish, timings = {"role": "assistant", "content": ""}, None, None
            for c in chunks:
                for ch in c.get("choices") or []:
                    d = ch["delta"]
                    for k in ("content", "reasoning_content"):
                        if d.get(k):
                            msg[k] = msg.get(k, "") + d[k]
                    for tc in d.get("tool_calls") or []:
                        msg.setdefault("tool_calls", []).append({k: v for k, v in tc.items() if k != "index"})
                    finish = ch["finish_reason"] or finish
                timings = c.get("timings") or timings
            return {"choices": [{"message": msg, "finish_reason": finish}], "timings": timings,
                    "n_chunks": len(chunks), "client_ms": round(ms, 1)}
        resp = json.load(r)
    resp["client_ms"] = round((time.time() - t0) * 1000, 1)
    return resp


def as_message(r):
    m = r["choices"][0]["message"]
    am = {"role": "assistant", "content": m.get("content") or ""}
    if m.get("tool_calls"):
        am["tool_calls"] = m["tool_calls"]
    if m.get("reasoning_content"):
        am["reasoning_content"] = m["reasoning_content"]
    return am


def tool_result(call):
    return {"role": "tool", "tool_call_id": call["id"],
            "content": "3 entries\nREADME.md\nsrc/\ntests/" if call["function"]["name"] == "list_dir"
            else "ERROR: not available in this test"}


def run(url, stream):
    rows = []

    def ask(name, msgs, **kw):
        r = post(url, {"messages": msgs, **GREEDY, **kw})
        rows.append({"name": name, **r})
        t = r["timings"]
        print(f"{name:14s} finish={r['choices'][0]['finish_reason']:10s} cache={t['cache_n']}({t['cache_source']}) "
              f"prefill={t['prompt_n']} gen={t['predicted_n']} render={t['render_ms']}ms tok={t['tokenize_ms']}ms "
              f"wall={t['wall_ms']}ms", flush=True)
        return r

    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "List the workspace root with list_dir, then tell me how many entries it has."}]
    r1 = ask("turn1", msgs, tools=TOOLS)
    msgs.append(as_message(r1))
    msgs += [tool_result(c) for c in r1["choices"][0]["message"].get("tool_calls") or []]
    r2 = ask("turn2", msgs, tools=TOOLS)
    msgs += [as_message(r2), {"role": "user", "content": "Thanks. In one sentence, what is usually inside tests/?"}]
    ask("turn3", msgs, tools=TOOLS)
    q = [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}]
    ask("nothink", q, max_tokens=64, chat_template_kwargs={"enable_thinking": False})
    ask("nothink_retry", q, max_tokens=64, chat_template_kwargs={"enable_thinking": False})
    if stream:
        ask("turn1_stream", msgs[:2], tools=TOOLS, stream=True)
    return rows


def key(r):
    m = r["choices"][0]["message"]
    calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or []]
    return m.get("reasoning_content") or "", m.get("content") or "", calls, r["choices"][0]["finish_reason"]


def overhead(r):
    t = r["timings"]
    return t["render_ms"] + t["tokenize_ms"], t["wall_ms"] - t["prompt_ms"] - t["predicted_ms"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8105")
    ap.add_argument("--out", required=True)
    ap.add_argument("--against", help="rows of another run: compare answers and overhead")
    ap.add_argument("--stream", action="store_true", help="also stream turn 1 and compare it with the plain answer")
    a = ap.parse_args()
    rows = run(a.url, a.stream)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    ok = True
    by = {r["name"]: r for r in rows}
    if "turn1_stream" in by and key(by["turn1_stream"]) != key(by["turn1"]):
        print("DIFF: streamed turn 1 differs from the plain one")
        ok = False
    if a.against:
        other = {r["name"]: r for r in map(json.loads, Path(a.against).read_text().splitlines())}
        print(f"{'request':14s} {'same':5s} {'render+tok ms':>22s} {'wall - engine ms':>22s}")
        for name, r in by.items():
            o = other.get(name)
            if o is None:
                continue
            same = key(r) == key(o)
            ok &= same
            (a1, b1), (a2, b2) = overhead(r), overhead(o)
            print(f"{name:14s} {str(same):5s} {a1:9.1f} vs {a2:9.1f} {b1:10.1f} vs {b2:9.1f}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
