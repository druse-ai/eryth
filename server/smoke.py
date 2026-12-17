#!/usr/bin/env python3
"""Smoke test against a running server (stdlib only): one tool-call round trip, then a follow-up turn.

    python3 smoke.py [--url http://127.0.0.1:8105] [--out smoke.json]

Checks: turn 1 returns a list_dir tool call with valid JSON arguments; turn 2 (after the tool result) is served from
the cache (prefills only the new suffix) and answers; turn 3 likewise. Prints timings per turn.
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


def chat(url, messages, **kw):
    body = {"messages": messages, "tools": TOOLS, "tool_choice": "auto", "temperature": 1.0, "top_p": 0.95,
            "top_k": 20, "min_p": 0.0, "max_tokens": 4096, "chat_template_kwargs": {"preserve_thinking": True}, **kw}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        resp = json.load(r)
    resp["client_ms"] = round((time.time() - t0) * 1000, 1)
    return resp


def show(i, r):
    t, u, ch = r["timings"], r["usage"], r["choices"][0]
    print(f"turn {i}: finish={ch['finish_reason']} prompt={u['prompt_tokens']} cache_n={t['cache_n']} "
          f"({t['cache_source']}) prefilled={t['prompt_n']} in {t['prompt_ms']:.0f} ms ({t['prompt_per_second']:.0f} t/s), "
          f"generated={t['predicted_n']} in {t['predicted_ms']:.0f} ms ({t['predicted_per_second']:.1f} t/s), "
          f"client {r['client_ms']:.0f} ms", flush=True)
    m = ch["message"]
    print(f"   reasoning: {(m.get('reasoning_content') or '')[:300]!r}")
    print(f"   content:   {(m.get('content') or '')[:300]!r}")
    for c in m.get("tool_calls") or []:
        print(f"   call:      {c['function']['name']}({c['function']['arguments']})")


def as_message(r):
    m = r["choices"][0]["message"]
    am = {"role": "assistant", "content": m.get("content") or ""}
    if m.get("tool_calls"):
        am["tool_calls"] = m["tool_calls"]
    if m.get("reasoning_content"):
        am["reasoning_content"] = m["reasoning_content"]
    return am


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8105")
    ap.add_argument("--out")
    a = ap.parse_args()
    with urllib.request.urlopen(a.url + "/health", timeout=10) as r:
        print("health:", json.load(r)["engine"])
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "List the workspace root with list_dir, then tell me how many entries it has."}]
    rows, ok = [], True
    r1 = chat(a.url, msgs)
    show(1, r1)
    rows.append(r1)
    calls = r1["choices"][0]["message"].get("tool_calls") or []
    if not calls or calls[0]["function"]["name"] != "list_dir":
        print("FAIL: turn 1 made no list_dir call")
        ok = False
    else:
        json.loads(calls[0]["function"]["arguments"])
        msgs.append(as_message(r1))
        for c in calls:
            msgs.append({"role": "tool", "tool_call_id": c["id"],
                         "content": "3 entries\nREADME.md\nsrc/\ntests/" if c["function"]["name"] == "list_dir"
                         else "ERROR: not available in this test"})
        r2 = chat(a.url, msgs)
        show(2, r2)
        rows.append(r2)
        t2 = r2["timings"]
        if t2["cache_n"] < r1["usage"]["prompt_tokens"]:
            print("FAIL: turn 2 did not reuse turn 1's prompt")
            ok = False
        msgs += [as_message(r2), {"role": "user", "content": "Thanks. In one sentence, what is usually inside tests/?"}]
        r3 = chat(a.url, msgs)
        show(3, r3)
        rows.append(r3)
        if r3["timings"]["cache_n"] < r2["usage"]["prompt_tokens"]:
            print("FAIL: turn 3 did not reuse turn 2's prompt")
            ok = False
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
