#!/usr/bin/env python3
"""A fake Breeze TTS 2 engine for testing the speech server without a GPU: `serve --model DIR`, JSON lines on stdin and
stdout as src/breeze_serve.mm speaks them (info, check, synthesize, cancel).

A segment's audio is ten chunks of MOCK_CHUNK_S seconds each (real sleeping, default 0), every sample holding the
request's seed / 1000, so a test can tell whose audio a client got. `check` refuses a text over 512 tokens; synthesize
exits on one, as an engine that was given more than its buffers hold. MOCK_LOG=<file>: each command's name is added as a
line (the server sends one info per start). MOCK_HANGUP=<path>: while that file exists, a synthesize removes it, closes
stdin and then streams for up to 20 s without a reply.
"""
import base64
import json
import os
import select
import struct
import sys
import time

MAX_TEXT = 512


def say(v):
    print(json.dumps(v), flush=True)


def lines():
    """stdin's lines, read without buffering, so that select() sees a waiting one."""
    buf = b""
    while chunk := os.read(0, 1 << 16):
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield json.loads(line)


def main():
    pause = float(os.environ.get("MOCK_CHUNK_S", "0"))
    for q in lines():
        cmd = q["cmd"]
        if path := os.environ.get("MOCK_LOG"):
            with open(path, "a") as f:
                f.write(cmd + "\n")
        if cmd == "info":
            say({"ok": True, "sample_rate": 24000})
        elif cmd in ("check", "synthesize"):
            n = max(len(q["cond_ids"]), len(q["uncond_ids"]))
            if n > MAX_TEXT:
                if cmd == "synthesize":
                    sys.exit(f"mock_breeze: {n} tokens in one segment")
                say({"ok": False, "error": f"{n} tokens, at most {MAX_TEXT} fit"})
                continue
            if cmd == "check":
                say({"ok": True})
                continue
            pcm = base64.b64encode(struct.pack("<f", q["seed"] / 1000) * 1920).decode()
            if os.path.exists(os.environ.get("MOCK_HANGUP") or "/nonexistent"):
                os.unlink(os.environ["MOCK_HANGUP"])
                os.close(0)
                for _ in range(1000):
                    say({"event": "audio", "f32_b64": pcm})
                    time.sleep(0.02)
                sys.exit(4)
            stop = "eos"
            for _ in range(10):
                if q["stream"] and select.select([0], [], [], 0)[0]:
                    stop = "cancelled"
                    break
                time.sleep(pause)
                if q["stream"]:
                    say({"event": "audio", "f32_b64": pcm})
            say({"ok": True, "stop": stop, **({} if q["stream"] else {"f32_b64": pcm})})
        elif cmd == "cancel":
            say({"ok": True})
        else:
            say({"ok": False, "error": f"unknown cmd: {cmd}"})


if __name__ == "__main__":
    main()
