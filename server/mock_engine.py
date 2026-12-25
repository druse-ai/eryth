#!/usr/bin/env python3
"""A fake eryth that speaks PROTOCOL.md, for testing the server without a GPU.

    mock_engine.py serve --model <dir with tokenizer.json> --ctx N
    mock_engine.py presets ... | drafters ... | --model DIR --ids FILE ...   the command line (mock_cli.py)

It keeps the live state and the snapshots as real token lists and enforces the protocol's rules (truncate only to
a snapshot position or n_tokens, prefill past ctx fails), so a test can check that the server's prompt cache leaves
the engine holding exactly the prompt. "Generation" replays scripted completions: MOCK_SCRIPT names a JSON file
holding a list of strings (raw text after the generation prompt, e.g. "think</think>answer<|im_end|>"), used in
order; when it runs out a default reply is made up. Timing is simulated (no sleeping): prefill 8.7 ms/token,
decode 12.6 ms/token, about the M4 Pro's measured speeds.

For structured Glimmer tests a script entry is a list of pieces at grammar choices. MOCK_JSON_BIN
names the binary whose CPU sampler fills in forced runs and masks a higher-scoring premature stop.

With --private, info says "purge": true (MOCK_NO_PURGE=1: it does not), and `purge` empties the live state
(MOCK_PURGE_FAILS=1: it is refused). MOCK_TRACE=<path>: after every command one line is added to that file, with the
command and everything the engine holds: {"cmd", "name", "live", "snaps"}.

Env: MOCK_SCRIPT (see above); MOCK_DEBUG=1 adds "state" (the live ids when generation started) to generate replies;
MOCK_STOP_IN_STATE=0 leaves a hit stop token out of the live state (default 1: like
eryth, which feeds every generated token); MOCK_PRESETS=1 reports a preset, its settings and
an MTP head in info (MOCK_PRESETS=nohead: no head); MOCK_LOAD_S=<s> sleeps before the first reply (slow load);
MOCK_DIE_AFTER=<n> exits after n commands (crash test); MOCK_NO_STREAM=1 imitates a protocol v0 engine (no
"protocol"/"stream" in info, generate never sends token events); MOCK_PREFILL_S=<s> sleeps per prefilled token;
MOCK_NO_START=<path>: exits at once while that file exists (an engine that cannot come back);
MOCK_GARBAGE=<path>: while that file exists, removes it and sends a line that is not JSON instead of a reply;
MOCK_HANGUP=<path>: while that file exists, removes it, refuses the command and closes stdin without exiting;
MOCK_REFUSE_SEED=<n> refuses generate with that seed (ok:false, the state unchanged);
MOCK_VISION=1 takes images ("vision" in info) and checks every prefill's images against its ids; with MOCK_DEBUG the
images of the live state, [position, width, height, hash], are generate's "images".

Snapshot memory (as an engine with a snapshot budget): a snapshot costs 1000 + 10 bytes per token while the live
state still starts with it (shared KV), 15 per token once the live state has diverged (a private copy). prefill,
generate, restore, truncate, snapshot, drop, reset and info replies carry "snapshot_bytes" {name: bytes} for every
snapshot held (MOCK_NO_SNAPSHOT_BYTES=1: an older engine without it). MOCK_SNAP_BUDGET=<bytes> (0 = none): after
those commands the oldest snapshots are evicted until the total fits; a snapshot that cannot fit even alone fails
with ok:false "snapshot: out of memory ...". With MOCK_DEBUG, info also reports "prefill_paths" (the "path" of
every prefill so far).
MOCK_REWIND=<n> (0 = off): info reports "rewind": n and truncate also goes back to any position at most n tokens
before n_tokens (as Muse Glimmer's engine does); off, truncate needs a snapshot position, as the Qwen4 engine.

Streaming (generate with "stream": true): one {"event": "token", "ids": [...]} line per chunk, chunk sizes cycling
through MOCK_STREAM_CHUNKS (default "1"; e.g. "1,3,2" imitates accepted speculative runs), MOCK_TOKEN_S seconds per
token (real sleeping, default 0; also without "stream"), then the usual reply. A line on stdin while streaming cancels, as in eryth: the
reply comes with finish "length" and the tokens sent so far (all in the live state), then the cancel line itself is
answered {"ok": true}.
"""
import argparse
import base64
import json
import math
import os
import select
import struct
import subprocess
import sys
import time

from tokenizers import Tokenizer


class Lines:
    """stdin as lines, plus a non-blocking "is a line waiting?" (sys.stdin's own buffering would hide it)."""

    def __init__(self, fd=0):
        self.fd, self.buf = fd, b""

    def _fill(self, timeout):
        if select.select([self.fd], [], [], timeout)[0]:
            data = os.read(self.fd, 65536)
            if not data:
                return False
            self.buf += data
        return True

    def pending(self):
        if b"\n" in self.buf:
            return True
        if not self._fill(0):
            return True       # EOF: the server is gone, stop like eryth (poll reports the hangup)
        return b"\n" in self.buf

    def __iter__(self):
        while True:
            while b"\n" not in self.buf:
                if not self._fill(None):
                    if self.buf:
                        line, self.buf = self.buf, b""
                        yield line.decode()
                    return
            line, self.buf = self.buf.split(b"\n", 1)
            yield line.decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["serve"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", default="auto")
    ap.add_argument("--kv", type=int, default=16)
    ap.add_argument("--preset", default="balanced")
    ap.add_argument("--fast-accept", type=float)  # the relaxed acceptance margin; None: the preset's
    ap.add_argument("--private", action="store_true")
    a, _ = ap.parse_known_args()
    a.ctx = 1048576 if a.ctx == "auto" else int(a.ctx)
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    if not hasattr(tok, "encode"):  # tokenizers 1.x
        tok = tok.compile()
    script = []
    if os.environ.get("MOCK_SCRIPT"):
        with open(os.environ["MOCK_SCRIPT"]) as f:
            script = json.load(f)
    debug = os.environ.get("MOCK_DEBUG") == "1"
    stop_in_state = os.environ.get("MOCK_STOP_IN_STATE", "1") == "1"
    die_after = int(os.environ.get("MOCK_DIE_AFTER", "0"))
    no_stream = os.environ.get("MOCK_NO_STREAM") == "1"
    send_sizes = os.environ.get("MOCK_NO_SNAPSHOT_BYTES") != "1"
    vision = os.environ.get("MOCK_VISION") == "1"
    budget = int(os.environ.get("MOCK_SNAP_BUDGET", "0"))
    rewind = int(os.environ.get("MOCK_REWIND", "0"))
    prefill_s = float(os.environ.get("MOCK_PREFILL_S", "0"))
    if os.path.exists(os.environ.get("MOCK_NO_START") or "/nonexistent"):
        sys.exit(1)
    paths = []
    time.sleep(float(os.environ.get("MOCK_LOAD_S", "0")))
    print(f"mock engine: model {a.model}, ctx {a.ctx}", file=sys.stderr, flush=True)

    chunks = [int(x) for x in os.environ.get("MOCK_STREAM_CHUNKS", "1").split(",")]
    token_s = float(os.environ.get("MOCK_TOKEN_S", "0"))
    stdin = Lines()
    live, snaps, n_cmds, n_gen = [], {}, 0, 0   # snaps: name -> ids, oldest first
    live_im, snap_im = [], {}                   # the images in them
    with open(os.path.join(a.model, "config.json")) as f:
        cfg = json.load(f)
    image_tok, vc = cfg.get("image_token_id"), cfg.get("vision_config") or {}
    side = vc.get("patch_size", 16) * (vc.get("spatial_merge_size") or vc.get("merge_size") or 2)  # pixels per token

    def take_images(c, ids):
        """The images of a prefill as eryth checks them: in order, whole, on image tokens."""
        out, at = [], 0
        for im in c.get("images") or []:
            w, h = im["width"], im["height"]
            if len(base64.b64decode(im["rgb"], validate=True)) != w * h * 3 or len(im["hash"]) != 64 or w % side or h % side:
                raise ValueError("images: bad size")
            n = w // side * (h // side)
            if im["at"] < at or im["at"] + n > len(ids) or set(ids[im["at"]:im["at"] + n]) != {image_tok}:
                raise ValueError("images: not on image tokens")
            at = im["at"] + n
            out.append([len(live) + im["at"], w, h, im["hash"]])
        # eryth takes image tokens in a chat without images as text; in one with images the server gives every one its image
        if (out or live_im) and sum(w // side * (h // side) for _, w, h, _ in out) != ids.count(image_tok):
            raise ValueError("images: image tokens without an image")
        return out

    def size(ids):
        return 1000 + (10 if live[:len(ids)] == ids else 15) * len(ids)

    def check_sampling(c):
        """The parameters eryth refuses (it reads the floats as 32-bit)."""
        def f32(k, d):
            try:
                return struct.unpack("f", struct.pack("f", float(c.get(k, d))))[0]
            except OverflowError:
                return math.inf
        if not (0 <= f32("temperature", 0) < math.inf and 0 < f32("top_p", 1) <= 1 and 0 <= f32("min_p", 0) <= 1):
            raise ValueError("temperature must be >= 0 and finite, top_p in (0, 1], min_p in [0, 1]")
        for k, hi in (("top_k", 2**31 - 1), ("max_tokens", 2**31 - 1), ("spec", 3), ("mtp", 3)):
            if not 0 <= int(c.get(k) or 0) <= hi:
                raise ValueError(f"{k} must be an integer in [0, {hi}]")

    def evict(keep=None):
        while budget and sum(size(v) for v in snaps.values()) > budget:
            old = next((k for k in snaps if k != keep), None)
            if old is None:
                break
            del snaps[old]
    for line in stdin:
        if not line.strip():
            continue
        n_cmds += 1
        if die_after and n_cmds > die_after:
            sys.exit(3)
        if os.path.exists(os.environ.get("MOCK_GARBAGE") or "/nonexistent"):
            os.unlink(os.environ["MOCK_GARBAGE"])
            print("not json", flush=True)
            continue
        if os.path.exists(os.environ.get("MOCK_HANGUP") or "/nonexistent"):
            os.unlink(os.environ["MOCK_HANGUP"])
            os.close(0)
            print(json.dumps({"ok": False, "error": "hung up"}), flush=True)
            time.sleep(60)
            sys.exit(4)
        cmd = None
        try:
            c = json.loads(line)
            cmd = c.get("cmd")
            r = {"ok": True}
            if cmd == "info":
                r.update(model="mock-qwen4", bits=4, vocab=tok.get_vocab_size(), ctx=a.ctx, n_tokens=len(live), kv_bits=a.kv,
                         snapshots=sorted(snaps))
                if rewind:
                    r["rewind"] = rewind
                if os.environ.get("MOCK_JSON_BIN"):
                    r["glimmer_json" if tok.token_to_id("<|eot|>") is not None else "qwen_json"] = True
                if not no_stream:
                    r.update(protocol=1, stream=True)
                if os.environ.get("MOCK_PRESETS", "0") != "0":
                    acc = a.fast_accept if a.fast_accept is not None else 2 if a.preset == "fast-lossy" else 0
                    r.update(preset=a.preset, mtp=os.environ["MOCK_PRESETS"] == "1", dflash=False,
                             settings={"kv_bits": a.kv, "ctx": a.ctx, "draft": "mtp", "draft_max": 1,
                                       "fast_accept": acc, "lossy": acc > 0, "exact": a.kv == 16 and acc == 0})
                r["vision"] = vision
                if a.private and os.environ.get("MOCK_NO_PURGE") != "1":
                    r["purge"] = True
                if debug:
                    r["prefill_paths"] = paths
            elif cmd == "reset":
                live, live_im = [], []
                r["n_tokens"] = 0
            elif cmd == "purge":
                if not a.private:
                    raise ValueError("purge needs eryth serve --private")
                if os.environ.get("MOCK_PURGE_FAILS") == "1":
                    raise ValueError("purge: refused")
                live, live_im = [], []
                r["n_tokens"] = 0
            elif cmd == "prefill":
                ids = c["ids"]  # empty: a no-op, as in eryth
                if len(live) + len(ids) > a.ctx:
                    raise ValueError("context full: n_tokens + ids > ctx")
                new_im = take_images(c, ids) if vision else []
                live_im = live_im + new_im
                time.sleep(prefill_s * len(ids))
                live = live + list(ids)
                paths.append(c.get("path"))
                r.update(n_tokens=len(live), prompt_n=len(ids), prompt_ms=round(8.7 * len(ids), 3), prompt_tps=115.0)
                if new_im:
                    r.update(image_n=len(new_im), image_ms=float(len(new_im)))
            elif cmd == "generate":
                if not live:
                    raise ValueError("empty state: prefill first")
                check_sampling(c)
                if c.get("seed") == int(os.environ.get("MOCK_REFUSE_SEED", "-1")):
                    raise ValueError("refused")
                state = list(live)
                if n_gen < len(script):
                    text = script[n_gen]
                else:
                    text = f"The prompt has {len(live)} tokens.</think>Mock reply {n_gen + 1}.<|im_end|>"
                n_gen += 1
                if "response_format" in c:
                    choices = [i for piece in text for i in tok.encode(piece, add_special_tokens=False).ids]
                    req = dict(c, choices=choices, vocab=tok.get_vocab_size(), proposal=tok.token_to_id("<|eot|>"))
                    if req["proposal"] is None:
                        req.update(proposal=tok.token_to_id("<|im_end|>"), prompt_end=live[-1])
                    result = subprocess.run([os.environ["MOCK_JSON_BIN"], "selftest-json", a.model],
                                            input=json.dumps(req), text=True, capture_output=True)
                    if result.returncode:
                        raise ValueError("constrained sampler failed: " + result.stderr)
                    sampled = json.loads(result.stdout)
                    ids = sampled["ids"]
                    r["longest_run"] = sampled["longest_run"]
                else:
                    ids = tok.encode(text, add_special_tokens=False).ids
                stops = set(c.get("stop_ids") or [])
                cut = next((i + 1 for i, t in enumerate(ids) if t in stops), None)
                finish = "stop"
                if cut is not None:
                    ids = ids[:cut]
                else:
                    finish = "length"  # a script entry without a stop token runs until max_tokens
                mx = int(c.get("max_tokens", 1 << 30))
                mx = min(mx, a.ctx - len(live))
                if len(ids) > mx:
                    ids, finish = ids[:mx], "length"
                if c.get("stream") and not no_stream:
                    sent, k = 0, 0
                    while sent < len(ids):
                        n = chunks[k % len(chunks)]
                        k += 1
                        time.sleep(token_s * n)
                        sys.stdout.write(json.dumps({"event": "token", "ids": ids[sent:sent + n]}) + "\n")
                        sys.stdout.flush()
                        sent += n
                        if sent < len(ids) and stdin.pending():
                            ids, finish = ids[:sent], "length"  # as eryth: like reaching max_tokens
                            break
                else:
                    time.sleep(token_s * len(ids))
                live = live + (ids if stop_in_state or finish != "stop" else ids[:-1])
                r.update(ids=ids, finish=finish, predicted_n=len(ids), predicted_ms=round(12.6 * len(ids), 3),
                         predicted_tps=79.4, n_tokens=len(live))
                if "draft" in c:  # as eryth: what drafted this reply
                    r["draft"] = "mtp" if c["draft"] == "preset" else "none"
                if c.get("mtp") or c.get("spec") or r.get("draft") == "mtp":  # as eryth: drafted and kept draft tokens
                    r.update(spec_drafted=2 * len(ids), spec_accepted=len(ids) // 2)
                if debug:
                    r["state"] = state
                    r["images"] = live_im
                    r["sampling"] = {k: c.get(k) for k in ("temperature", "top_p", "top_k", "min_p", "seed")}
                    r["drafts"] = {k: c.get(k) for k in ("spec", "mtp")}
                    if "draft" in c:
                        r["drafts"]["draft"] = c["draft"]
            elif cmd == "snapshot":
                snaps.pop(c["name"], None)
                snaps[c["name"]], snap_im[c["name"]] = list(live), list(live_im)
                evict(keep=c["name"])
                if budget and size(live) > budget:
                    del snaps[c["name"]]
                    raise MemoryError(f"snapshot: out of memory ({size(live)} bytes, budget {budget})")
                r.update(n_tokens=len(live), bytes=size(live))
            elif cmd == "restore":
                if c["name"] not in snaps:
                    raise ValueError(f"restore: no snapshot {c['name']!r}")
                live, live_im = list(snaps[c["name"]]), list(snap_im[c["name"]])
                r["n_tokens"] = len(live)
            elif cmd == "truncate":
                n = int(c["n"])
                keep = [i for i in live_im if i[0] < n]
                at_snap = any(len(s) == n and s == live[:n] and snap_im[k] == keep for k, s in snaps.items())
                if n != len(live) and not at_snap and not (rewind and 0 < n < len(live) and len(live) - n <= rewind):
                    raise ValueError(f"truncate {n}: not a snapshot position")
                live, live_im = live[:n], keep
                r["n_tokens"] = n
            elif cmd == "cancel":
                pass  # generation already over (or just cancelled): nothing to do
            elif cmd == "drop":
                if snaps.pop(c["name"], None) is None:
                    raise ValueError("no such snapshot")
            else:
                raise ValueError(f"unknown cmd {cmd!r}")
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        if cmd in ("prefill", "generate", "restore", "truncate", "snapshot", "drop", "reset", "info", "purge"):
            evict()
            if send_sizes:
                r["snapshot_bytes"] = {k: size(v) for k, v in snaps.items()}
        if os.environ.get("MOCK_TRACE"):
            with open(os.environ["MOCK_TRACE"], "a") as f:
                f.write(json.dumps({"cmd": cmd, "name": c.get("name"), "live": live, "snaps": snaps}) + "\n")
        sys.stdout.write(json.dumps(r) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    if sys.argv[1:2] != ["serve"]:
        import mock_cli
        mock_cli.main(sys.argv[1:])
    else:
        main()
