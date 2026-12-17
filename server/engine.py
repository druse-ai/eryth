"""The eryth engine process (PROTOCOL.md) and the server-side prompt cache.

Engine: `<engine cmd> serve --model <dir> --ctx N` as a child process, one JSON line per command on stdin, one
JSON line back on stdout; its stderr goes to ours (or a log file).

Prompt cache: we keep the token ids of the engine's live state and of every snapshot. For a new prompt we pick
the longest of (a) the live state, if it is a prefix of the prompt and reusable, or (b) a snapshot whose ids are a
prefix of the prompt, and prefill only the rest. The engine keeps the next-token logits in the live state and in
snapshots, so a prompt that is fully cached (a retried request) needs no prefill at all. After the prompt is in, we
snapshot it (newest K kept). The delta-net state cannot be rewound, so a partial match of the live state is useless;
that is what the snapshots are for.

Exact caching (the default): a cached state gives the same logits as a fresh engine prefilling the same prompt.
Every prefill is sent with "path": "batched" (the engine's batched prefill is split-invariant: A then B == A+B;
its short-prompt chunk8 path is not), and a state holding generated tokens (decode arithmetic) is never reused:
after `generate` the live state is not a cache candidate, so the next turn restores the snapshot of the previous
prompt and prefills the reply with the rest. cache_generated=True (server --cache-generated) reuses the live
state with its generated tokens as before: faster agent turns, but not exact.

Snapshot memory: an engine that manages its snapshot budget replies to prefill, generate, restore, truncate,
snapshot, drop, reset and info with "snapshot_bytes" {name: current bytes} for every snapshot it still holds; a
name missing from it was evicted. We refresh our byte counts from it and forget what it no longer lists (an engine
without the field is taken at its `snapshot` reply's "bytes"). A `snapshot` that fails for memory leaves the prompt
uncached; the request goes on.
"""
import json
import os
import subprocess
import threading
import time
from collections import OrderedDict


class EngineError(RuntimeError):
    pass


class EngineDied(EngineError):
    pass


class Engine:
    def __init__(self, cmd, model_dir, ctx, log=None, extra=()):
        self.cmd = [*cmd, "serve", "--model", str(model_dir), "--ctx", str(ctx), *extra]
        self.log = log
        self.proc = None
        self.lock = threading.Lock()
        self.on_reply = None      # called with every reply (ok or not, before raising), e.g. PromptCache.sync

    def start(self):
        stderr = open(self.log, "ab") if self.log else None
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                     bufsize=0, start_new_session=True)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def call(self, cmd, **fields):
        """Send one command, wait for its reply. Raises EngineError on ok:false, EngineDied if the pipe breaks."""
        line = json.dumps({"cmd": cmd, **fields}, separators=(",", ":")).encode() + b"\n"
        with self.lock:
            if not self.alive():
                raise EngineDied(f"engine is not running (exit {self.proc.poll() if self.proc else None})")
            try:
                self.proc.stdin.write(line)
                self.proc.stdin.flush()
                reply = self.proc.stdout.readline()
            except (BrokenPipeError, OSError) as e:
                raise EngineDied(f"engine pipe: {e}") from e
        if not reply:
            raise EngineDied(f"engine closed stdout (exit {self.proc.wait(5) if self.proc else None})")
        try:
            r = json.loads(reply)
        except json.JSONDecodeError as e:
            raise EngineError(f"engine sent a non-JSON line: {reply[:200]!r}") from e
        if self.on_reply:
            self.on_reply(r)
        if not r.get("ok"):
            raise EngineError(f"{cmd}: {r.get('error', 'ok false')}")
        return r

    def call_stream(self, cmd, on_event, **fields):
        """A command that streams (`generate` with stream=true): every line without "ok" is an event, passed to
        on_event(event); the line with "ok" is the reply, returned as call() does. on_event returning True (or
        raising) sends {"cmd":"cancel"}: the engine stops at the next token boundary and replies as usual, then
        answers the cancel line itself, which is read here too so the pipe stays in step. An exception from
        on_event is returned in the reply as "event_error" (not raised: the caller must still account for the
        tokens the engine generated). An engine without streaming just replies once (no events)."""
        line = json.dumps({"cmd": cmd, **fields}, separators=(",", ":")).encode() + b"\n"
        cancel = b'{"cmd":"cancel"}\n'
        err = None
        with self.lock:
            if not self.alive():
                raise EngineDied(f"engine is not running (exit {self.proc.poll() if self.proc else None})")
            try:
                self.proc.stdin.write(line)
                self.proc.stdin.flush()
                cancelled = False
                while True:
                    raw = self.proc.stdout.readline()
                    if not raw:
                        break
                    try:
                        r = json.loads(raw)
                    except json.JSONDecodeError as e:
                        raise EngineDied(f"engine sent a non-JSON line: {raw[:200]!r}") from e  # pipe out of step
                    if "ok" in r:
                        break
                    if cancelled:
                        continue
                    try:
                        stop = on_event(r)
                    except Exception as e:  # noqa: BLE001 - finish the command, return it
                        err, stop = e, True
                    if stop:
                        self.proc.stdin.write(cancel)
                        self.proc.stdin.flush()
                        cancelled = True
                if raw and cancelled and not self.proc.stdout.readline():
                    raw = b""
            except (BrokenPipeError, OSError) as e:
                raise EngineDied(f"engine pipe: {e}") from e
        if not raw:
            raise EngineDied(f"engine closed stdout (exit {self.proc.wait(5) if self.proc else None})")
        if self.on_reply:
            self.on_reply(r)
        if not r.get("ok"):
            raise EngineError(f"{cmd}: {r.get('error', 'ok false')}")
        if err is not None:
            r["event_error"] = err
        r["cancelled"] = cancelled  # the engine replies as if max_tokens were reached (finish "length")
        return r

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(10)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.proc.pid, 15)
                    self.proc.wait(10)
                except (OSError, subprocess.TimeoutExpired):
                    os.killpg(self.proc.pid, 9)
        if self.proc:
            for f in (self.proc.stdin, self.proc.stdout):
                try:
                    f.close()
                except OSError:
                    pass


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    # compare in blocks first: prompts are 100k+ tokens and Python per-element loops are slow
    step = 4096
    while i + step <= n and a[i:i + step] == b[i:i + step]:
        i += step
    while i < n and a[i] == b[i]:
        i += 1
    return i


class PromptCache:
    """Drives the engine for one request's prompt. Not thread-safe: the server runs one request at a time."""

    def __init__(self, engine, keep=4, max_bytes=0, cache_generated=False):
        self.engine = engine
        engine.on_reply = self.sync
        self.keep = keep
        self.max_bytes = max_bytes
        self.cache_generated = cache_generated
        self.live = []                    # token ids of the engine's live state
        self.live_ok = True               # the live state may be reused (False: it holds generated tokens, exact mode)
        self.snaps = OrderedDict()        # name -> {"ids": [...], "bytes": n}, oldest first
        self.seq = 0
        self.totals = {"requests": 0, "prompt_tokens": 0, "cache_n": 0, "prompt_n": 0, "live_hits": 0,
                       "snap_hits": 0, "misses": 0, "evicted": 0, "snapshot_failed": 0}

    def clear(self, drop=False):
        """Forget the cache. drop=True also frees the engine's snapshots (after an engine error; a restarted
        engine has none)."""
        if drop:
            for name in list(self.snaps):
                try:
                    self.engine.call("drop", name=name)
                except EngineError:
                    pass
        self.live, self.snaps, self.live_ok = [], OrderedDict(), True

    def sync(self, r):
        """An engine reply: refresh snapshot sizes from its "snapshot_bytes", forget snapshots it no longer holds."""
        sb = r.get("snapshot_bytes")
        if not isinstance(sb, dict):
            return
        for name in list(self.snaps):
            if name in sb:
                self.snaps[name]["bytes"] = int(sb[name])
            else:
                del self.snaps[name]
                self.totals["evicted"] += 1

    def _drop(self, name):
        try:
            self.engine.call("drop", name=name)
        except EngineError as e:
            if "no such snapshot" not in str(e):  # already gone (evicted by the engine): fine
                raise

    def _evict(self):
        """Keep the newest `keep` snapshots and, with max_bytes, stay under it (by the engine's current sizes)."""
        while len(self.snaps) > self.keep or (self.max_bytes and len(self.snaps) > 1 and
                                              sum(s["bytes"] for s in self.snaps.values()) > self.max_bytes):
            old, _ = self.snaps.popitem(last=False)
            self._drop(old)

    def plan(self, prompt):
        """-> (source, n) where source is "live", a snapshot name, or None (reset); n = cached tokens."""
        best, n_best = None, 0
        limit = len(prompt)
        if self.live_ok and 0 < len(self.live) <= limit and lcp(self.live, prompt) == len(self.live):
            best, n_best = "live", len(self.live)
        for name, s in self.snaps.items():
            k = len(s["ids"])
            if n_best < k <= limit and lcp(s["ids"], prompt) == k:
                best, n_best = name, k
        return best, n_best

    def load(self, prompt):
        """Get `prompt` into the engine's live state. Returns stats for timings."""
        source, n = self.plan(prompt)
        t0 = time.time()
        if source is None:
            self.engine.call("reset")
            self.live, self.live_ok = [], True
        elif source != "live":
            r = self.engine.call("restore", name=source)
            self.snaps.move_to_end(source)        # recently useful: evict it last
            self.live, self.live_ok = list(self.snaps[source]["ids"]), True
            if r.get("n_tokens") is not None and r["n_tokens"] != len(self.live):
                raise EngineError(f"restore {source}: engine has {r['n_tokens']} tokens, expected {len(self.live)}")
        cache_ms = (time.time() - t0) * 1000
        if n < len(prompt):
            # always the batched path: split-invariant, so a cached prefix plus this prefill == a fresh prefill
            r = self.engine.call("prefill", ids=prompt[n:], path="batched")
        else:                                     # fully cached: the state already has the next-token logits
            r = {"n_tokens": n, "prompt_n": 0, "prompt_ms": 0.0}
        self.live = list(prompt)
        if r.get("n_tokens") is not None and r["n_tokens"] != len(prompt):
            raise EngineError(f"prefill: engine has {r['n_tokens']} tokens, expected {len(prompt)}")
        snap = self._snapshot(prompt)
        t = self.totals
        t["requests"] += 1
        t["prompt_tokens"] += len(prompt)
        t["cache_n"] += n
        t["prompt_n"] += r.get("prompt_n", len(prompt) - n)
        t["live_hits" if source == "live" else "misses" if source is None else "snap_hits"] += 1
        return {"source": source or "none", "cache_n": n, "prompt_n": r.get("prompt_n", len(prompt) - n),
                "prompt_ms": r.get("prompt_ms", 0.0), "cache_ms": cache_ms, **snap}

    def _snapshot(self, prompt):
        for name, s in self.snaps.items():
            if s["ids"] == prompt:                # e.g. a retried request: one snapshot is enough
                self.snaps.move_to_end(name)
                return {"snapshot": name, "snapshot_bytes": s["bytes"]}
        self.seq += 1
        name = f"p{self.seq}"
        try:
            r = self.engine.call("snapshot", name=name)
        except EngineDied:
            raise
        except EngineError as e:
            if "memory" not in str(e):
                raise
            # the engine cannot fit it even after evicting: this prompt stays uncached, the request goes on
            self.totals["snapshot_failed"] += 1
            return {"snapshot": None, "snapshot_bytes": 0}
        sb = r.get("snapshot_bytes")
        if isinstance(sb, dict) and name not in sb:  # evicted at once (sync already forgot the older ones)
            return {"snapshot": None, "snapshot_bytes": 0}
        self.snaps[name] = {"ids": list(prompt), "bytes": int(sb[name]) if isinstance(sb, dict) else r.get("bytes", 0)}
        self._evict()
        return {"snapshot": name if name in self.snaps else None, "snapshot_bytes": r.get("bytes", 0)}

    def generated(self, gen_ids, n_tokens):
        """After generate: the live state is the prompt plus (some of) the generated ids. Unless cache_generated,
        a live state holding generated tokens is not reused (decode arithmetic differs from prefill)."""
        n0 = len(self.live)
        full = self.live + list(gen_ids)
        self.live = full[:n_tokens] if n_tokens is not None else full
        if len(self.live) > n0 and not self.cache_generated:
            self.live_ok = False
        self._evict()                     # snapshot sizes may have grown (copy-on-write as the live state diverged)

    def snapshot_bytes(self):
        return sum(s["bytes"] for s in self.snaps.values())
