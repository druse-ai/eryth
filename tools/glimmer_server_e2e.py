#!/usr/bin/env python3
"""Muse Glimmer through a running `eryth server` (OpenAI API), at the model card's sampling: a tool call, the tool
result and the streamed answer, then the first turn again twice (time to first token from the prompt cache).

  glimmer_server_e2e.py http://127.0.0.1:PORT        prints each turn and "E2E PASS" or "E2E FAIL" (exit 1)
"""
import json, sys, time, urllib.request
URL = sys.argv[1]
SP = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                         "required": ["city"]}}}]
def post(body, stream=False):
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps({**body, **SP, "stream": stream}).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.perf_counter(); first = None; out = []
    with urllib.request.urlopen(req, timeout=600) as r:
        if not stream:
            return json.loads(r.read()), time.perf_counter() - t, None
        for line in r:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                if first is None: first = time.perf_counter() - t
                out.append(json.loads(line[6:]))
    return out, time.perf_counter() - t, first
msgs = [{"role": "user", "content": "What's the weather in Lisbon right now? Use the tool."}]
r, dt, _ = post({"model": "m", "messages": msgs, "tools": tools, "max_tokens": 1024})
m = r["choices"][0]["message"]
print("turn1", round(dt, 2), "s finish", r["choices"][0]["finish_reason"], "tool_calls", json.dumps(m.get("tool_calls")),
      "reasoning", len(m.get("reasoning_content") or ""), "content", repr((m.get("content") or "")[:120]), "usage", r.get("usage"))
ok = bool(m.get("tool_calls")) and m["tool_calls"][0]["function"]["name"] == "get_weather"
if ok:
    tc = m["tool_calls"][0]
    msgs += [m, {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps({"city": "Lisbon", "temp_c": 19, "sky": "clear"})}]
    ev, dt, ttft = post({"model": "m", "messages": msgs, "tools": tools, "max_tokens": 1024}, stream=True)
    txt = "".join((e["choices"][0]["delta"].get("content") or "") for e in ev if e.get("choices"))
    print("turn2 streamed", round(dt, 2), "s ttft", round(ttft, 3), "answer", repr(txt[:200]))
    ok &= "19" in txt or "clear" in txt.lower()
for i in range(2):
    ev, dt, ttft = post({"model": "m", "messages": msgs[:1], "tools": tools, "max_tokens": 16}, stream=True)
    print("repeat turn1 ttft", round(ttft, 3), "s")
print("E2E", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
