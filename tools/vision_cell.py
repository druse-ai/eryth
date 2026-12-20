#!/usr/bin/env python3
"""Does this model answer images on this Mac? Starts `eryth server`, asks over HTTP and prints PASS or FAIL per item:
a photo, a sign, a chart, a follow-up in a second turn, and a tool call filled in from a picture. Greedy. stdlib only.

  vision_cell.py --model DIR [--exe build/eryth] [--port 8399] [--thinking] [--server-args "..."]   (under the GPU lock)

Qwen answers without thinking first unless --thinking. Muse Glimmer always thinks: it is asked for low effort.

The last line is a JSON row: machine, chip, macOS, model folder, binary hash, and every item's answer. Exit code 1 if
an item failed. It stops only the server it started, and refuses a port that is in use.
"""
import argparse
import base64
import hashlib
import json
import platform
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

FIX = Path(__file__).resolve().parent.parent / "fixtures"
TOOL = {"type": "function", "function": {
    "name": "add_departure", "description": "Add a train departure to the user's calendar.",
    "parameters": {"type": "object", "required": ["platform", "time", "destination"], "properties": {
        "platform": {"type": "integer"}, "time": {"type": "string", "description": "24-hour time, HH:MM"},
        "destination": {"type": "string"}}}}}


def user(text, *files):
    parts = []
    for f in files:
        kind = {".jpg": "jpeg"}.get(Path(f).suffix, Path(f).suffix[1:])
        url = f"data:image/{kind};base64," + base64.b64encode((FIX / f).read_bytes()).decode()
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return {"role": "user", "content": parts + [{"type": "text", "text": text}]}


def sysctl(k):
    return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--exe", default="build/eryth")
    ap.add_argument("--port", type=int, default=8399)
    ap.add_argument("--ctx", default="16384")
    ap.add_argument("--thinking", action="store_true", help="let the model think first (its template's default)")
    ap.add_argument("--max-tokens", type=int, default=0, help="per answer; default 300, Muse Glimmer 1500, with --thinking 3000")
    ap.add_argument("--server-args", default="")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", a.port)) == 0:
            sys.exit(f"port {a.port} is in use")
    for sig in (signal.SIGTERM, signal.SIGHUP):  # a cancelled job stops its server too (the finally below)
        signal.signal(sig, lambda *_: sys.exit(143))
    log = tempfile.NamedTemporaryFile("w+", suffix=".log")
    srv = subprocess.Popen([a.exe, "server", "--model", a.model, "--port", str(a.port), "--ctx", a.ctx, *shlex.split(a.server_args)],
                           stdout=subprocess.DEVNULL, stderr=log)
    items, fails = {}, 0
    glimmer = json.loads((Path(a.model) / "config.json").read_text()).get("model_type") == "muse_glimmer"
    effort = {} if a.thinking else {"reasoning_effort": "low"} if glimmer else {"chat_template_kwargs": {"enable_thinking": False}}
    last = {}

    def check(name, ok, answer):
        nonlocal fails
        fails += not ok
        items[name] = {"pass": bool(ok), "answer": answer}
        print(f"{'PASS' if ok else 'FAIL'} {name}: {json.dumps(answer, ensure_ascii=False)}", flush=True)
        if not ok and last:
            print(f"     finish_reason {last['finish']}, {last['tokens']} tokens, reasoning: ...{(last['reasoning'] or '')[-300:]!r}", flush=True)

    def ask(messages, **kw):
        b = {"messages": messages, "temperature": 0, "max_tokens": a.max_tokens or (3000 if a.thinking else 1500 if glimmer else 300), **effort, **kw}
        last.clear()
        q = urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(q, timeout=900) as r:
                d = json.load(r)
            c = d["choices"][0]
            last.update(finish=c.get("finish_reason"), tokens=d["usage"]["completion_tokens"], reasoning=c["message"].get("reasoning_content"))
            return c["message"]
        except urllib.error.HTTPError as e:
            return {"content": f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}", "error": True}
        except OSError as e:
            return {"content": f"no answer: {e}", "error": True}

    def has(m, *patterns):
        return not m.get("error") and all(re.search(p, m.get("content") or "", re.I | re.S) for p in patterns)

    try:
        deadline = time.monotonic() + 600
        while True:
            if srv.poll() is not None or time.monotonic() > deadline:
                log.seek(0)
                print("FAIL the server did not come up:\n" + log.read()[-1500:])
                sys.exit(1)
            try:
                if json.load(urllib.request.urlopen(url + "/health", timeout=5)).get("status") == "ok":
                    break
            except OSError:
                time.sleep(0.5)
        props = json.load(urllib.request.urlopen(url + "/props", timeout=30))
        check("server takes images", props.get("modalities", {}).get("vision") is True, props.get("modalities"))
        m = ask([user("What is in this photo? Answer in one or two sentences.", "photo/earthrise.jpg")])
        check("photo", has(m, r"\bearth\b", r"\b(moon|lunar)"), m.get("content"))
        m = ask([user("Read all the text on this sign.", "vision/text.png")])
        check("sign", has(m, r"platform 7", r"16:42", r"harwick"), m.get("content"))
        chat = [user("List every day in this chart with its value.", "vision/chart.png")]
        m = ask(chat)
        check("chart", has(m, r"mon\D*12", r"tue\D*30", r"wed\D*21"), m.get("content"))
        chat += [{"role": "assistant", "content": m.get("content") or ""},
                 user("Which day had the highest value, and by how much is it higher than the lowest day?")]
        m = ask(chat)
        check("follow-up in a second turn", has(m, r"tue", r"\b18\b"), m.get("content"))
        m = ask([user("Add the departure on this sign to my calendar.", "vision/text.png")], tools=[TOOL])
        calls = [c["function"] for c in m.get("tool_calls") or []]
        try:
            g = json.loads(calls[0]["arguments"]) if len(calls) == 1 else {}
        except ValueError:
            g = {}
        ok = len(calls) == 1 and calls[0]["name"] == "add_departure" and str(g.get("platform")) == "7"
        check("tool call", ok and g.get("time") == "16:42" and "harwick" in str(g.get("destination")).lower(),
              calls or m.get("content"))
    finally:
        if fails:
            log.seek(0)
            print("the server's log ends with:\n" + log.read()[-1500:], flush=True)
        srv.terminate()
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            srv.kill()
    print(json.dumps({"kind": "vision_cell", "chip": sysctl("machdep.cpu.brand_string"), "memory_gb": int(sysctl("hw.memsize")) >> 30,
                      "macos": platform.mac_ver()[0], "model": Path(a.model).name, "thinking": a.thinking or ("low" if glimmer else False),
                      "version": subprocess.run([a.exe, "--version"], capture_output=True, text=True).stdout.strip(),
                      "exe_sha256": hashlib.sha256(Path(a.exe).read_bytes()).hexdigest()[:16], "items": items, "fails": fails},
                     ensure_ascii=False))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
