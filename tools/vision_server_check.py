#!/usr/bin/env python3
"""Image questions through `eryth server` on the real model (stdlib only): one image, several images, several turns, a
second server that has nothing cached, drafted against plain, streaming. Greedy, no or little thinking; the answers are checked
for words the pictures in fixtures/vision make certain.

  vision_server_check.py --model SNAPSHOT_DIR [--exe build/eryth] [--port 8399]        (under the GPU lock)
"""
import argparse
import base64
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PICS = Path(__file__).resolve().parent.parent / "fixtures" / "vision"


def part(name):
    kind = {"jpg": "jpeg"}.get(name.rpartition(".")[2], name.rpartition(".")[2])
    return {"type": "image_url", "image_url": {"url": f"data:image/{kind};base64," + base64.b64encode((PICS / name).read_bytes()).decode()}}


def user(text, *names):
    return {"role": "user", "content": [part(n) for n in names] + [{"type": "text", "text": text}]}


class Server:
    def __init__(self, a, *extra):
        self.url = f"http://127.0.0.1:{a.port}"
        # Muse Glimmer always reasons first
        self.opts = {"max_tokens": 1000, "reasoning_effort": "low"} if a.glimmer else \
            {"max_tokens": 160, "chat_template_kwargs": {"enable_thinking": False}}
        self.p = subprocess.Popen([a.exe, "server", "--model", a.model, "--port", str(a.port), "--ctx", "16384", *extra],
                                  stdout=subprocess.DEVNULL)
        for _ in range(600):
            if self.p.poll() is not None:
                sys.exit("the server exited")
            try:
                if json.load(urllib.request.urlopen(self.url + "/health", timeout=5)).get("status") == "ok":
                    return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(0.5)
        sys.exit("the server did not come up")

    def ask(self, messages, **kw):
        b = {"messages": messages, "temperature": 0, **self.opts, **kw}
        q = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(q, timeout=600) as r:
            if not kw.get("stream"):
                d = json.load(r)
                return d["choices"][0]["message"]["content"], d["timings"]
            text = ""
            for line in r:
                if line.startswith(b"data: {"):
                    for c in json.loads(line[6:]).get("choices", []):
                        text += c["delta"].get("content") or ""
            return text, {}

    def stop(self):
        self.p.terminate()
        self.p.wait(60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--exe", default="build/eryth")
    ap.add_argument("--port", type=int, default=8399)
    a = ap.parse_args()
    a.glimmer = json.loads((Path(a.model) / "config.json").read_text())["model_type"] == "muse_glimmer"
    fails = 0

    def check(name, ok, note=""):
        nonlocal fails
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + note if note else ''}", flush=True)

    has = lambda text, *words: all(w.lower() in text.lower() for w in words)
    s = Server(a)
    try:
        one = [user("Which shapes are in this picture, and what colour is each?", "shapes.png")]
        t1, m1 = s.ask(one)
        check("one image", has(t1, "circle", "red", "triangle", "green", "blue"), json.dumps(t1))
        check("its timings", (m1["image_n"], m1["image_tokens"], m1["image_encoded_n"]) == (1, 391 if a.glimmer else 300, 1))
        check("streaming gives the same answer", s.ask(one, stream=True)[0] == t1)
        two = one + [{"role": "assistant", "content": t1}, user("What does this sign say?", "text.png")]
        t2, m2 = s.ask(two)
        check("second turn, another image", has(t2, "Platform 7", "16:42", "Harwick"), json.dumps(t2))
        check("the first image came from the cache", (m2["image_n"], m2["image_encoded_n"]) == (2, 1), str(m2.get("cache_n")))
        three = two + [{"role": "assistant", "content": t2}, user("Back to the first picture: what shape is on the left?")]
        t3, m3 = s.ask(three)
        check("third turn about the first image", has(t3, "circle") and m3["image_encoded_n"] == 0, json.dumps(t3))
        both = [user("What does the first picture show, and what does the second say?", "chart.png", "text.png")]
        t4, _ = s.ask(both)
        check("two images in one message", has(t4, "Tue", "30", "Harwick"), json.dumps(t4))
        kinds = {n: s.ask([user("Which shapes do you see?", n)])[0] for n in ("photo.jpg", "palette.png", "two-frames.gif", "large.png")}
        check("JPEG, palette PNG, GIF, 6.75 megapixels", all(has(t, "circle", "triangle") for t in kinds.values()), json.dumps(kinds))
        kinds = {n: s.ask([user("Read the text.", n)])[0] for n in ("rotated.jpg", "lossless.webp")}
        check("EXIF-rotated JPEG, WebP", all(has(t, "Platform 7", "Harwick") for t in kinds.values()), json.dumps(kinds))
        try:
            s.ask([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}])
            check("a remote URL is refused", False)
        except urllib.error.HTTPError as e:
            check("a remote URL is refused", e.code == 400, e.read().decode()[:200])
        plain = s.ask([{"role": "user", "content": "What is 17 + 25?"}])[0]
        check("text after images", has(plain, "42"), json.dumps(plain))
    finally:
        s.stop()
    s = Server(a, "--exact-plain")  # nothing cached, nothing drafted
    try:
        check("uncached, undrafted server: same three-turn answer", s.ask(three)[0] == t3)
        check("uncached, undrafted server: same two-image answer", s.ask(both)[0] == t4)
        check("uncached, undrafted server: same first answer", s.ask(one)[0] == t1)
    finally:
        s.stop()
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
