#!/usr/bin/env python3
"""Read signs through `eryth server`, word for word. Greedy, every sign on an empty cache. stdlib only.

  vision_signs.py --model DIR [--signs fixtures/signs] [--exe build/eryth] [--port 8398] [--out FILE] [--server-args "..."]

--signs holds signs.json, {file name: the text on it}. Case, line breaks and markdown marks don't count; everything else
does. The last line is a JSON row; --out writes it to a file too. Exit code 1 when a sign is misread.
"""
import argparse
import base64
import json
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PROMPT = "Write exactly the text on this sign, nothing else."


def plain(s):
    return " ".join(re.sub(r"[*#`\"]", " ", s or "").upper().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--signs", default=str(Path(__file__).resolve().parent.parent / "fixtures" / "signs"))
    ap.add_argument("--exe", default="build/eryth")
    ap.add_argument("--port", type=int, default=8398)
    ap.add_argument("--ctx", default="8192")
    ap.add_argument("--out")
    ap.add_argument("--server-args", default="")
    a = ap.parse_args()
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", a.port)) == 0:
            sys.exit(f"port {a.port} is in use")
    signs = json.loads((Path(a.signs) / "signs.json").read_text())
    glimmer = json.loads((Path(a.model) / "config.json").read_text()).get("model_type") == "muse_glimmer"
    opts = {"reasoning_effort": "low", "max_tokens": 1500} if glimmer else {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 80}
    url, log = f"http://127.0.0.1:{a.port}", tempfile.NamedTemporaryFile("w+", suffix=".log")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit(143))
    srv = subprocess.Popen([a.exe, "server", "--model", a.model, "--port", str(a.port), "--ctx", a.ctx, "--snapshots", "0",
                            *shlex.split(a.server_args)], stdout=subprocess.DEVNULL, stderr=log)
    rows = {}
    try:
        end = time.monotonic() + 600
        while True:
            if srv.poll() is not None or time.monotonic() > end:
                log.seek(0)
                sys.exit("the server did not come up:\n" + log.read()[-1500:])
            try:
                if json.load(urllib.request.urlopen(url + "/health", timeout=5)).get("status") == "ok":
                    break
            except OSError:
                time.sleep(0.3)
        for f, want in signs.items():
            img = "data:image/png;base64," + base64.b64encode((Path(a.signs) / f).read_bytes()).decode()
            b = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img}}, {"type": "text", "text": PROMPT}]}],
                 "temperature": 0, **opts}
            q = urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(q, timeout=600))
            got, t = r["choices"][0]["message"].get("content") or "", r.get("timings", {})
            rows[f] = {"ok": plain(got) == plain(want), "want": want, "got": got, "image_tokens": t.get("image_tokens"),
                       "image_ms": round((t.get("image_decode_ms") or 0) + (t.get("image_encode_ms") or 0), 1), "prompt_ms": t.get("prompt_ms")}
            print("ok  " if rows[f]["ok"] else "BAD ", f, repr(want), "" if rows[f]["ok"] else "-> " + repr(got[:100]), flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            srv.kill()
    n = sum(r["ok"] for r in rows.values())
    row = json.dumps({"kind": "vision_signs", "model": Path(a.model).name, "server_args": a.server_args, "read": n, "signs": len(rows), "rows": rows}, ensure_ascii=False)
    print(f"{n} of {len(rows)} signs")
    print(row)
    if a.out:
        Path(a.out).write_text(row + "\n")
    sys.exit(0 if n == len(rows) else 1)


if __name__ == "__main__":
    main()
