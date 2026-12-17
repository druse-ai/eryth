#!/usr/bin/env python3
"""End-to-end test of `eryth serve` (PROTOCOL.md), stdlib only.

  serve_test.py --model SNAPSHOT_DIR --ids ids.txt [--exe build/eryth] [--ctx N] [--gen 32] [--split 0.75]

Checks (all greedy unless noted):
  1. prefill A, snapshot, generate; restore, generate again -> identical tokens
  2. prefill A+B in one call vs prefill A then B -> same greedy continuation; reports max |logprob diff| of the
     next-token distribution (full vocab)
  3. copy-on-write: restore A, prefill different text over the same positions, generate; restore the longer
     snapshot (A+B) -> its continuation is unchanged
  4. sampling with a seed is reproducible; stop_ids stop with finish=stop; truncate to a snapshot position works
  5. greedy with prompt-lookup speculation (spec=3) gives the plain greedy tokens, stops, and continues exactly
Prints one JSON row at the end (speed + results) for tools/bench.sh.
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


class Engine:
    def __init__(self, exe, model, ctx):
        args = [exe, "serve", "--model", model] + (["--ctx", str(ctx)] if ctx else [])
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def __call__(self, **req):
        t = time.perf_counter()
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            sys.exit(f"engine exited (cmd {req.get('cmd')})")
        r = json.loads(line)
        r["_client_ms"] = (time.perf_counter() - t) * 1e3
        if not r.get("ok") and not req.get("_expect_fail"):
            sys.exit(f"{req.get('cmd')} failed: {r}")
        return r

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=60)


def logsoftmax_file(path):
    with open(path, "rb") as f:
        data = f.read()
    v = struct.unpack(f"{len(data) // 4}f", data)
    m = max(v)
    lse = m + math.log(sum(math.exp(x - m) for x in v))
    return [x - lse for x in v]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--exe", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "eryth"))
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--split", type=float, default=0.75)
    a = ap.parse_args()
    ids = [int(x) for x in open(a.ids).read().replace(",", " ").split()]
    k = int(len(ids) * a.split)
    A, B = ids[:k], ids[k:]
    G = a.gen
    tmp = tempfile.mkdtemp(prefix="serve_test_", dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".scratch"))
    e = Engine(a.exe, a.model, a.ctx)
    info = e(cmd="info")
    print("info", info, file=sys.stderr)
    res = {"checks": {}}
    ok_all = True

    def check(name, cond, detail=""):
        nonlocal ok_all
        res["checks"][name] = bool(cond)
        ok_all &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", file=sys.stderr)

    # 0. batched prefill vs 8-token passes (the latter is bit-identical to token-by-token decode)
    e(cmd="reset")
    rc = e(cmd="prefill", ids=ids, path="chunk8")
    res["prefill_chunk8"] = {"n": rc["prompt_n"], "ms": rc["prompt_ms"], "tps": rc["prompt_tps"]}
    fa = os.path.join(tmp, "la.bin")
    e(cmd="logits", k=5, dump=fa)
    ga = e(cmd="generate", max_tokens=G, temperature=0)
    e(cmd="reset")
    rb_ = e(cmd="prefill", ids=ids, path="batched")
    res["prefill_batched"] = {"n": rb_["prompt_n"], "ms": rb_["prompt_ms"], "tps": rb_["prompt_tps"]}
    fb = os.path.join(tmp, "lb.bin")
    e(cmd="logits", k=5, dump=fb)
    gb = e(cmd="generate", max_tokens=G, temperature=0)
    la, lb = logsoftmax_file(fa), logsoftmax_file(fb)
    order = sorted(range(len(la)), key=lambda i: -la[i])
    res["batched_vs_decode_max_logprob_diff"] = max(abs(x - y) for x, y in zip(la, lb))
    res["batched_vs_decode_top20_logprob_diff"] = max(abs(la[i] - lb[i]) for i in order[:20])
    n_same = 0
    while n_same < min(len(ga["ids"]), len(gb["ids"])) and ga["ids"][n_same] == gb["ids"][n_same]:
        n_same += 1
    res["batched_vs_decode_greedy_prefix"] = n_same
    # informational: any change of summation order (fast math, other tilings) moves the logits of this model by
    # O(1) nats through bf16 expert near-ties, so this is reported, not asserted (README "Prefill exactness")
    res["batched_same_next_token"] = ga["ids"][0] == gb["ids"][0]
    print(f"[INFO] batched vs decode: same next token {ga['ids'][0] == gb['ids'][0]}, "
          f"max |dlogprob| {res['batched_vs_decode_max_logprob_diff']:.4g} top-20 {res['batched_vs_decode_top20_logprob_diff']:.4g}, "
          f"greedy prefix {n_same}/{G}, {rc['prompt_tps']:.0f} -> {rb_['prompt_tps']:.0f} tok/s", file=sys.stderr)
    for f in (fa, fb):
        os.remove(f)

    # 1. snapshot / restore
    e(cmd="reset")
    r = e(cmd="prefill", ids=A)
    res["prefill_A"] = {"n": r["prompt_n"], "ms": r["prompt_ms"], "tps": r["prompt_tps"]}
    s = e(cmd="snapshot", name="A")
    res["snapshot_A"] = {"bytes": s["bytes"], "ms": s["ms"]}
    g1 = e(cmd="generate", max_tokens=G, temperature=0)
    res["gen1"] = {"n": g1["predicted_n"], "ms": g1["predicted_ms"], "tps": g1["predicted_tps"]}
    rr = e(cmd="restore", name="A")
    res["restore_ms"] = rr["ms"]
    g2 = e(cmd="generate", max_tokens=G, temperature=0)
    check("restore_same_greedy", g1["ids"] == g2["ids"], f"{g1['ids'][:8]}... vs {g2['ids'][:8]}...")
    check("generate_n_tokens", g2["n_tokens"] == len(A) + len(g2["ids"]))

    # 2. A+B in one go vs A then B
    e(cmd="reset")
    r1 = e(cmd="prefill", ids=A + B)
    res["prefill_AB"] = {"n": r1["prompt_n"], "ms": r1["prompt_ms"], "tps": r1["prompt_tps"]}
    f1 = os.path.join(tmp, "l1.bin")
    e(cmd="logits", k=5, dump=f1)
    e(cmd="snapshot", name="AB")
    h1 = e(cmd="generate", max_tokens=G, temperature=0)
    e(cmd="restore", name="A")
    e(cmd="prefill", ids=B)
    f2 = os.path.join(tmp, "l2.bin")
    e(cmd="logits", k=5, dump=f2)
    h2 = e(cmd="generate", max_tokens=G, temperature=0)
    l1, l2 = logsoftmax_file(f1), logsoftmax_file(f2)
    top = max(range(len(l1)), key=lambda i: l1[i])
    diff = max(abs(x - y) for x, y in zip(l1, l2))
    diff_top = max(abs(l1[i] - l2[i]) for i in sorted(range(len(l1)), key=lambda i: -l1[i])[:20])
    res["split_prefill_max_logprob_diff"] = diff
    res["split_prefill_top20_logprob_diff"] = diff_top
    check("split_prefill_same_greedy", h1["ids"] == h2["ids"], f"max |dlogprob| {diff:.4g} (top-20 {diff_top:.4g}), argmax {top}")

    # 3. copy-on-write: overwrite positions past A with other text, then go back to the longer snapshot
    e(cmd="restore", name="A")
    other = list(reversed(B))
    e(cmd="prefill", ids=other)
    e(cmd="generate", max_tokens=8, temperature=0)
    e(cmd="restore", name="AB")
    h3 = e(cmd="generate", max_tokens=G, temperature=0)
    check("cow_restore_longer", h3["ids"] == h1["ids"])
    e(cmd="restore", name="A")
    g3 = e(cmd="generate", max_tokens=G, temperature=0)
    check("cow_restore_shorter", g3["ids"] == g1["ids"])

    # 4. sampling, stop ids, truncate
    e(cmd="restore", name="A")
    s1 = e(cmd="generate", max_tokens=G, temperature=0.8, top_p=0.95, top_k=40, min_p=0.05, seed=1234)
    e(cmd="restore", name="A")
    s2 = e(cmd="generate", max_tokens=G, temperature=0.8, top_p=0.95, top_k=40, min_p=0.05, seed=1234)
    check("sample_seed_reproducible", s1["ids"] == s2["ids"], f"{s1['ids'][:8]}")
    res["gen_sampled"] = {"n": s1["predicted_n"], "ms": s1["predicted_ms"], "tps": s1["predicted_tps"]}
    e(cmd="restore", name="A")
    stop = g1["ids"][5]
    st = e(cmd="generate", max_tokens=G, temperature=0, stop_ids=[stop])
    j = g1["ids"].index(stop)
    check("stop_ids", st["finish"] == "stop" and st["ids"] == g1["ids"][: j + 1], f"{st['finish']} {len(st['ids'])}")
    # after the stop the state continues exactly like the uninterrupted run
    cont = e(cmd="generate", max_tokens=G - j - 1, temperature=0)
    check("continue_after_stop", st["ids"] + cont["ids"] == g1["ids"][: len(st["ids"]) + len(cont["ids"])])
    t = e(cmd="truncate", n=len(A))
    check("truncate_to_snapshot", t["n_tokens"] == len(A))
    g4 = e(cmd="generate", max_tokens=G, temperature=0)
    check("truncate_same_greedy", g4["ids"] == g1["ids"])
    bad = e(cmd="truncate", n=len(A) + 3, _expect_fail=True)
    check("truncate_rejects_other", not bad["ok"])
    # 5. prompt-lookup speculation (spec=3) emits the plain greedy tokens and leaves the same state
    e(cmd="restore", name="A")
    half = G // 2
    p1 = e(cmd="generate", max_tokens=half, temperature=0, spec=3)
    p2 = e(cmd="generate", max_tokens=G - half, temperature=0, spec=3)
    check("spec_same_greedy", p1["ids"] + p2["ids"] == g1["ids"], f"drafted {p1['spec_drafted'] + p2['spec_drafted']} "
          f"accepted {p1['spec_accepted'] + p2['spec_accepted']} passes {p1['passes'] + p2['passes']}")
    res["gen_spec"] = {"n": p1["predicted_n"] + p2["predicted_n"], "ms": p1["predicted_ms"] + p2["predicted_ms"],
                       "drafted": p1["spec_drafted"] + p2["spec_drafted"], "accepted": p1["spec_accepted"] + p2["spec_accepted"]}
    e(cmd="restore", name="A")
    ps = e(cmd="generate", max_tokens=G, temperature=0, stop_ids=[stop], spec=3)
    check("spec_stop_ids", ps["finish"] == "stop" and ps["ids"] == g1["ids"][: j + 1], f"{ps['finish']} {len(ps['ids'])}")
    pc = e(cmd="generate", max_tokens=G - j - 1, temperature=0)
    check("spec_continue_after_stop", ps["ids"] + pc["ids"] == g1["ids"][: len(ps["ids"]) + len(pc["ids"])])
    e(cmd="drop", name="A")
    info = e(cmd="info")
    check("drop", info["snapshots"] == ["AB"], str(info["snapshots"]))
    e.close()
    for f in (f1, f2):
        os.remove(f)
    os.rmdir(tmp)
    import socket
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kind": "serve_test", "machine": socket.gethostname(),
           "ids": os.path.basename(a.ids), "prompt": len(ids), "split": k, "gen": G, "ok": ok_all,
           "prefill_tps": res["prefill_AB"]["tps"], "decode_tps": res["gen1"]["tps"], **res}
    print(json.dumps(row))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
