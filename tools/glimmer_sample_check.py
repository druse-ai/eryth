#!/usr/bin/env python3
"""Muse Glimmer speculative sampling: distribution check and speed, through `eryth serve` (docs/protocol.md).

  glimmer_sample_check.py dist  --exe build/eryth --model DIR --ids A.txt [B.txt ...] [--n 300] [--gen 16]
  glimmer_sample_check.py speed --exe build/eryth --model DIR --ids A.txt [B.txt ...] [--gen 256] [--reps 3]

Sampling settings are the model card's unless given: temperature 1, top_p 0.95, top_k 64.

dist: per prompt (the last 512 tokens of each ids file, a snapshot restored before every request), N generations of
GEN tokens with seeds 0..N-1 drafted (the default: DFlash 2 and prompt lookup), N plain ("draft": "none") with the
same seeds and N plain with seeds N..2N-1. Drafted and plain tokens come from different random streams, so the check
compares distributions: per position 1..GEN, the total variation distance (TVD) between the empirical token
distributions of drafted and plain, and of the two plain sets (the sampling noise a correct implementation shows);
and over all positions pooled. It passes when the drafted-vs-plain TVD is within the plain-vs-plain TVD's spread
(mean over positions within 1.15x + 0.01 of it, pooled within 1.15x + 0.01). Also: the same seed drafted twice gives
the same tokens. Prints one JSON line per prompt and a summary.

speed: per prompt, prefill once, then REPS rounds of a GEN-token sampled generate, plain and drafted alternating with
the order rotated (seed = round), restoring the prefill snapshot before each; decode tok/s from the engine's
predicted_tps and the drafted rounds' accepted / drafted counts; decode tokens per joule of each round from SMC system
power over its generate call (tools/power_log.py, logged for the whole run; no reading at the start: it stops). One
JSON line per prompt.
"""
import argparse
import collections
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import Engine  # noqa: E402
import power_log  # noqa: E402


def tvd(a, b):
    ca, cb = collections.Counter(a), collections.Counter(b)
    na, nb = sum(ca.values()), sum(cb.values())
    return 0.5 * sum(abs(ca[t] / na - cb[t] / nb) for t in set(ca) | set(cb))


def gen(e, req, sp, seed, n, drafted):
    e(cmd="restore", name="P")
    t0 = time.time()
    r = e(cmd="generate", max_tokens=n, seed=seed, **sp, **req) if drafted else \
        e(cmd="generate", max_tokens=n, seed=seed, draft="none", **sp)
    r["_window"] = (t0, time.time())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["dist", "speed"])
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--gen", type=int, default=0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--engine-args", default="")
    a = ap.parse_args()
    sp = {"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k}
    e = Engine(a.exe, a.model, a.ctx, ["--quiet"] + a.engine_args.split())
    info = e(cmd="info")
    if not info.get("dflash"):
        sys.exit("no DFlash drafter loaded")
    drafted_req = {"_default": True}
    plog = None
    if a.what == "speed":  # power over the whole run, for tokens per joule
        plog = os.path.join(tempfile.gettempdir(), f"glimmer_sample_power_{os.getpid()}.jsonl")
        subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "power_log.py"), plog,
                          "--until-pid", str(os.getpid())])
        time.sleep(2)
        first = open(plog).readline() if os.path.exists(plog) else ""
        if '"power_w": ' not in first or '"error"' in first:
            sys.exit(f"no power reading (tools/power_log.py): {first.strip()}")
    ok_all = True
    summary = []
    for path in a.ids:
        ids = [int(x) for x in open(path).read().replace(",", " ").split()]
        if a.what == "dist":
            ids = ids[-512:]
        e(cmd="reset")
        e(cmd="prefill", ids=ids)
        e(cmd="snapshot", name="P")
        name = os.path.basename(path)
        if a.what == "dist":
            G = a.gen or 16
            d, p1, p2 = [], [], []
            dn = an = 0
            for s in range(a.n):
                r = gen(e, drafted_req, sp, s, G, True)
                d.append(r["ids"]); dn += r["spec_drafted"]; an += r["spec_accepted"]
                p1.append(gen(e, drafted_req, sp, s, G, False)["ids"])
                p2.append(gen(e, drafted_req, sp, a.n + s, G, False)["ids"])
            again = [gen(e, drafted_req, sp, s, G, True)["ids"] for s in range(5)]
            same_seed = all(x == y for x, y in zip(again, d[:5]))
            L = min(len(x) for x in d + p1 + p2)
            tv_d = [tvd([x[k] for x in d], [x[k] for x in p1]) for k in range(L)]
            tv_p = [tvd([x[k] for x in p2], [x[k] for x in p1]) for k in range(L)]
            pool_d = tvd([t for x in d for t in x[:L]], [t for x in p1 for t in x[:L]])
            pool_p = tvd([t for x in p2 for t in x[:L]], [t for x in p1 for t in x[:L]])
            ok = (statistics.mean(tv_d) <= 1.15 * statistics.mean(tv_p) + 0.01 and pool_d <= 1.15 * pool_p + 0.01
                  and same_seed)
            ok_all &= ok
            row = {"kind": "glimmer-sample-dist", "prompt": name, "n": a.n, "gen": G, "positions": L, **sp,
                   "tvd_drafted_plain": [round(v, 4) for v in tv_d], "tvd_plain_plain": [round(v, 4) for v in tv_p],
                   "tvd_mean": [round(statistics.mean(tv_d), 4), round(statistics.mean(tv_p), 4)],
                   "tvd_pooled": [round(pool_d, 4), round(pool_p, 4)], "same_seed_same_tokens": same_seed,
                   "drafted": dn, "accepted": an, "pass": ok, "info_settings": info.get("settings")}
        else:
            G = a.gen or 256
            res = {"plain": [], "drafted": []}
            runs = {"plain": [], "drafted": []}
            dn = an = 0
            for r_ in range(a.reps):
                for m in (["plain", "drafted"] if r_ % 2 == 0 else ["drafted", "plain"]):
                    r = gen(e, drafted_req, sp, r_, G, m == "drafted")
                    res[m].append(r["predicted_tps"])
                    runs[m].append(r)
                    if m == "drafted":
                        dn += r["spec_drafted"]; an += r["spec_accepted"]
            row = {"kind": "glimmer-sample-speed", "prompt": name, "prompt_tokens": len(ids), "gen": G, **sp,
                   "plain_tps": res["plain"], "drafted_tps": res["drafted"],
                   "median": [statistics.median(res["plain"]), statistics.median(res["drafted"])],
                   "speedup": statistics.median(res["drafted"]) / statistics.median(res["plain"]),
                   "drafted": dn, "accepted": an}
            time.sleep(2)  # the power readings of the second after the last round
            pw = [json.loads(l) for l in open(plog) if l.strip()]
            for m in ("plain", "drafted"):
                en = [power_log.energy_rows(pw, *r["_window"]) for r in runs[m]]
                row[f"{m}_tokens_per_j"] = [round(len(r["ids"]) / x["energy_j"], 4) if x["energy_j"] else None
                                            for r, x in zip(runs[m], en)]
                row[f"{m}_energy"] = en
        print(json.dumps(row), flush=True)
        summary.append(row)
    if plog:
        os.remove(plog)
    if a.what == "dist":
        print(json.dumps({"kind": "glimmer-sample-dist-summary", "pass": ok_all}))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
