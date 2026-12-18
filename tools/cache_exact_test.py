#!/usr/bin/env python3
"""Is prompt caching exact? Compares the full next-token logits (raw float32 rows from the engine's `logits` dump)
of a state built in pieces against the same tokens prefilled fresh in one call. stdlib only.

  cache_exact_test.py --model SNAPSHOT_DIR --ids ids.txt [--exe build/eryth] [--ctx N] [--gen 32]

Splits tested with "path": "batched" on every piece (the server's policy) must be byte-identical: N-1+1, N-8+8,
15+1 vs 16, 1+N-1, and a snapshot restore followed by the rest. Reported for information (expected to differ):
the engine's default path choice (a short suffix goes through the 8-token decode path) and a live state whose tail
was generated (decode arithmetic) against the same tokens prefilled fresh. Also checks the protocol hardening:
malformed requests and out-of-range ids are rejected, the engine keeps serving, and snapshot_bytes is reported.
Prints one JSON row at the end for tools/bench.sh.
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time

VOCAB = 248320


class Engine:
    def __init__(self, exe, model, ctx, dump_dir, env=None):
        args = [exe, "serve", "--preset", "none", "--model", model, "--dump-dir", dump_dir] + (["--ctx", str(ctx)] if ctx else [])
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                                  env={**os.environ, **(env or {})})

    def raw(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        out = self.p.stdout.readline()
        if not out:
            sys.exit(f"engine exited after {line[:80]!r}")
        return json.loads(out)

    def __call__(self, expect_ok=True, **req):
        r = self.raw(json.dumps(req))
        if expect_ok and not r.get("ok"):
            sys.exit(f"{req.get('cmd')} failed: {r}")
        return r

    def close(self):
        self.p.stdin.close()
        self.p.wait(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--exe", default="build/eryth")
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--gen", type=int, default=32)
    a = ap.parse_args()
    ids = [int(x) for x in open(a.ids).read().replace(",", " ").split()]
    N = len(ids)
    tmp = tempfile.mkdtemp(prefix="cache_exact_")
    e = Engine(a.exe, a.model, a.ctx, tmp)
    info = e(cmd="info")
    rows, fails = {}, 0

    def logits(tag):
        path = os.path.join(tmp, tag + ".f32")
        e(cmd="logits", k=1, dump=tag + ".f32")
        with open(path, "rb") as f:
            b = f.read()
        os.remove(path)
        return b

    def state(pieces, path="batched"):
        e(cmd="reset")
        for p in pieces:
            e(cmd="prefill", ids=p, **({"path": path} if path else {}))

    def diff(x, y):
        fx, fy = struct.unpack(f"{VOCAB}f", x), struct.unpack(f"{VOCAB}f", y)
        def lse(v):
            m = max(v)
            return m + math.log(sum(math.exp(t - m) for t in v))
        lx, ly = lse(fx), lse(fy)
        return max(abs((p - lx) - (q - ly)) for p, q in zip(fx, fy))

    def check(name, ref, got, must):
        nonlocal fails
        same = ref == got
        d = 0.0 if same else diff(ref, got)
        ok = same or not must
        fails += not ok
        rows[name] = {"identical": same, "max_dlogprob": round(d, 6), "must_match": must}
        print(f"{'PASS' if ok else 'FAIL'} {name}: {'bytes identical' if same else f'differs, max |dlogprob| {d:.4f}'}"
              f"{'' if must else ' (informational)'}", flush=True)

    t0 = time.time()
    state([ids]); full = logits("full")
    state([ids[:N - 1], ids[N - 1:]]); check(f"batched {N - 1}+1 vs {N}", full, logits("a"), True)
    state([ids[:N - 8], ids[N - 8:]]); check(f"batched {N - 8}+8 vs {N}", full, logits("b"), True)
    state([ids[:1], ids[1:]]); check(f"batched 1+{N - 1} vs {N}", full, logits("c"), True)
    state([ids[:16]]); f16 = logits("f16")
    state([ids[:15], ids[15:16]]); check("batched 15+1 vs 16", f16, logits("d"), True)
    # the server's restore path: snapshot of a prompt, generate past it, restore, prefill the rest batched
    state([ids[:N - 8]])
    rec = e(cmd="snapshot", name="p")["bytes"]  # its recurrent state (no private KV yet)
    e(cmd="generate", max_tokens=a.gen)
    e(cmd="restore", name="p")
    e(cmd="prefill", ids=ids[N - 8:], path="batched")
    check(f"restore {N - 8} + batched 8 vs {N}", full, logits("e"), True)
    # informational: the engine's default path for a short suffix (8-token passes, decode arithmetic)
    state([ids[:N - 8], ids[N - 8:]], path=None); check(f"default path {N - 8}+8 (suffix chunk8) vs {N}", full, logits("g"), False)
    # informational: a generated tail (decode arithmetic) vs the same tokens prefilled fresh
    P = ids[:N // 2]
    state([P])
    g = e(cmd="generate", max_tokens=a.gen)["ids"]
    live = logits("live")
    state([P + g]); check(f"live {len(P)}+{len(g)} generated vs fresh batched", logits("h"), live, False)
    # protocol hardening: rejected requests leave the engine serving
    for bad in ['{"cmd": "prefill", "ids": [1, 2', '{"cmd": "prefill", "ids": [1.5]}', '{"cmd": "prefill", "ids": [248320]}',
                '{"cmd": "prefill", "ids": "abc"}', '{"cmd": "generate", "max_tokens": -1}',
                '{"cmd": "generate", "seed": 1.5}', '{"cmd": "generate", "top_p": 0}', 'not json']:
        r = e.raw(bad)
        ok = r.get("ok") is False and "error" in r
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} rejects {bad!r}: {r.get('error')}", flush=True)
    sb = e(cmd="info").get("snapshot_bytes")
    ok = isinstance(sb, dict) and "p" in sb and sb["p"] > 0
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} info reports snapshot_bytes {sb}", flush=True)
    e(cmd="drop", name="p")
    e.close()
    # snapshot memory budget: a second engine whose budget leaves room for one snapshot's recurrent state plus 20 MB
    # over its allocation at the first snapshot (s1 below)
    if rec:
        e = Engine(a.exe, a.model, a.ctx, tmp, env={"QW_SNAP_HEADROOM": str(rec + 20_000_000)})
        e(cmd="prefill", ids=ids, path="batched")
        r1 = e(cmd="snapshot", name="s1")
        r = e(cmd="prefill", ids=ids[:16], path="batched")      # the live state moves on: s1 stays shared, no copy
        ok = r.get("snapshot_bytes", {}).get("s1") == r1["bytes"]
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} shared snapshot costs no copy: {r.get('snapshot_bytes')}", flush=True)
        e(cmd="reset")
        r = e(cmd="prefill", ids=ids[N // 2:], path="batched")  # overwrites s1's positions: its copy does not fit
        ok = r.get("evicted") == ["s1"] and r.get("snapshot_bytes") == {}
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} copy-on-write over budget evicts instead: {r.get('evicted')} {r.get('snapshot_bytes')}",
              flush=True)
        e(cmd="snapshot", name="s2")
        r = e(cmd="snapshot", name="s3")                          # two recurrent states do not fit: s2 goes
        ok = r.get("evicted") == ["s2"] and list(r.get("snapshot_bytes", {})) == ["s3"]
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} snapshot over budget evicts the least recently used: {r.get('evicted')}", flush=True)
        r = e(cmd="restore", name="s3")
        ok = r.get("n_tokens") == N - N // 2
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} restore after evictions: n_tokens {r.get('n_tokens')}", flush=True)
        e.close()
    os.rmdir(tmp)
    print(json.dumps({"kind": "cache_exact_test", "ids": os.path.basename(a.ids), "prompt": N, "ctx": info["ctx"],
                      "kv_bits": info.get("kv_bits"), "nax": info.get("nax"), "wall_s": round(time.time() - t0, 1),
                      "results": rows, "fails": fails}))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
