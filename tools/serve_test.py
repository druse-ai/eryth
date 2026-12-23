#!/usr/bin/env python3
"""End-to-end test of `eryth serve` (docs/protocol.md), stdlib only.

  serve_test.py --model SNAPSHOT_DIR --ids ids.txt [--exe build/eryth] [--ctx N] [--gen 32] [--split 0.75] [--engine-args "..."]

Checks (all greedy unless noted):
  1. prefill A, snapshot, generate; restore, generate again -> identical tokens
  2. prefill A+B in one call vs prefill A then B -> same greedy continuation; reports max |logprob diff| of the
     next-token distribution (full vocab)
  3. copy-on-write: restore A, prefill different text over the same positions, generate; restore the longer
     snapshot (A+B) -> its continuation is unchanged
  4. sampling with a seed is reproducible; stop_ids stop with finish=stop; truncate to a snapshot position works
  5. greedy with prompt-lookup speculation (spec=3) gives the plain greedy tokens, stops, and continues exactly
  6. streaming (docs/protocol.md, v1): the token events add up to the reply's ids, which equal the non-streamed ones
     (greedy, spec=3, sampled with a seed, stop_ids); a cancel stops generation with the state holding exactly the
     tokens sent, so greedy continues as if never interrupted; streamed vs plain decode speed over --stream-gen tokens
  7. with --mtp-weights: greedy MTP drafts (mtp=1..3, and the default with no mtp field) give the plain greedy
     tokens, also after a restore, a split prefill, a plain/MTP mix and a stop; sampled MTP is seed-reproducible
     and its speculative token follows the model's distribution (TV against the exact probabilities, next to plain
     sampling's TV); streamed MTP (mtp=1) sends the same ids as the non-streamed reply; after branching from a
     snapshot and restoring a longer one, MTP drafting (mtp=2, greedy and three seeds) accepts the same drafts in
     every round as a run that never branched (copy-on-write of the MTP layer's entry)
  8. presets: info names the preset and its settings; with a drafter loaded, "draft": "preset" gives the plain greedy
     tokens (also across a restore, a stop and a plain/drafted mix), and sampled requests stay seed-reproducible;
     with a DFlash drafter loaded the same for "dflash": 3. Plain vs drafted speed over --stream-gen tokens, greedy
     and sampled
  9. a generate field of the wrong type is refused; info with a model directory name of 250 characters is valid JSON
The engine starts with --preset none unless --preset names one (the MTP checks then run if the preset found a head).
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
    def __init__(self, exe, model, ctx, extra=()):
        args = [exe, "serve", "--model", model] + (["--ctx", str(ctx)] if ctx else []) + list(extra)
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def __call__(self, **req):
        t = time.perf_counter()
        # plain unless the check asks otherwise: an engine with an MTP head drafts by default (fast exact decoding);
        # _default=True sends the request as is, to check that default
        if req.get("cmd") == "generate" and not req.pop("_default", False) and not ({"spec", "dflash", "draft"} & req.keys()):
            req.setdefault("mtp", 0)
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

    def stream(self, cancel_after=None, **req):
        """generate with stream=true -> the reply plus _events (ids per event), _t (client ms of each event since
        the request), _ack (the cancel's own reply when cancel_after=k sent one after k events)."""
        t = time.perf_counter()
        if not ({"spec", "dflash", "draft"} & req.keys()):
            req.setdefault("mtp", 0)  # plain unless asked, as in __call__
        self.p.stdin.write(json.dumps({**req, "cmd": "generate", "stream": True}) + "\n")
        self.p.stdin.flush()
        evs, ts, cancelled = [], [], False
        while True:
            line = self.p.stdout.readline()
            if not line:
                sys.exit("engine exited (stream)")
            r = json.loads(line)
            if "ok" in r:
                break
            evs.append(r["ids"])
            ts.append((time.perf_counter() - t) * 1e3)
            if cancel_after is not None and len(evs) >= cancel_after and not cancelled:
                self.p.stdin.write('{"cmd": "cancel"}\n')
                self.p.stdin.flush()
                cancelled = True
        r["_client_ms"] = (time.perf_counter() - t) * 1e3
        if not r.get("ok"):
            sys.exit(f"stream generate failed: {r}")
        r["_events"], r["_t"] = evs, ts
        r["_ack"] = json.loads(self.p.stdout.readline()) if cancelled else None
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


def mtp_checks(e, A, B, G, g1, h1, stop, j, tmp, res, check, dist_n):
    """6. MTP drafting. g1/h1: plain greedy after A and after A+B; stop = g1[j]."""
    def sums(rs):
        return {k: sum(r[k] for r in rs) for k in ("spec_drafted", "spec_accepted", "passes", "predicted_n", "predicted_ms")}
    res["mtp"] = {}
    for k in (1, 2, 3):
        e(cmd="restore", name="A")
        half = G // 2
        r1 = e(cmd="generate", max_tokens=half, temperature=0, mtp=k)
        r2 = e(cmd="generate", max_tokens=G - half, temperature=0, mtp=k)
        t = sums([r1, r2])
        res["mtp"][f"greedy_{k}"] = t
        check(f"mtp{k}_same_greedy", r1["ids"] + r2["ids"] == g1["ids"],
              f"drafted {t['spec_drafted']} accepted {t['spec_accepted']} passes {t['passes']} "
              f"{t['predicted_n'] / t['predicted_ms'] * 1e3:.1f} tok/s")
    # plain first, then MTP: the plain loop keeps the MTP cache up to date
    e(cmd="restore", name="A")
    r1 = e(cmd="generate", max_tokens=G // 3, temperature=0)
    r2 = e(cmd="generate", max_tokens=G - G // 3, temperature=0, mtp=2)
    check("mtp_after_plain", r1["ids"] + r2["ids"] == g1["ids"], f"accepted {r2['spec_accepted']}/{r2['spec_drafted']}")
    # the longer snapshot and a split prefill (A, then B) feed the MTP cache like one prefill
    e(cmd="restore", name="AB")
    r = e(cmd="generate", max_tokens=G, temperature=0, mtp=2)
    check("mtp_restore_AB", r["ids"] == h1["ids"], f"accepted {r['spec_accepted']}/{r['spec_drafted']}")
    e(cmd="restore", name="A")
    e(cmd="prefill", ids=B)
    r = e(cmd="generate", max_tokens=G, temperature=0, mtp=2)
    check("mtp_split_prefill", r["ids"] == h1["ids"], f"accepted {r['spec_accepted']}/{r['spec_drafted']}")
    e(cmd="restore", name="A")
    ps = e(cmd="generate", max_tokens=G, temperature=0, stop_ids=[stop], mtp=3)
    check("mtp_stop_ids", ps["finish"] == "stop" and ps["ids"] == g1["ids"][: j + 1], f"{ps['finish']} {len(ps['ids'])}")
    pc = e(cmd="generate", max_tokens=G - j - 1, temperature=0, mtp=3)
    check("mtp_continue_after_stop", ps["ids"] + pc["ids"] == g1["ids"][: len(ps["ids"]) + len(pc["ids"])])
    # sampled MTP: reproducible with a seed
    samp = dict(temperature=0.8, top_p=0.95, top_k=40, min_p=0.05)
    e(cmd="restore", name="A")
    s1 = e(cmd="generate", max_tokens=G, seed=99, mtp=2, **samp)
    e(cmd="restore", name="A")
    s2 = e(cmd="generate", max_tokens=G, seed=99, mtp=2, **samp)
    check("mtp_sample_seed_reproducible", s1["ids"] == s2["ids"], f"accepted {s1['spec_accepted']}/{s1['spec_drafted']}")
    res["mtp"]["sampled"] = sums([s1])
    # distribution: after A the second generated token is the first speculative one (mtp=1, max_tokens=2). Runs whose
    # first token is the greedy t0 are kept; the exact distribution of the second one comes from a decode-equivalent
    # prefill of A + t0 (path chunk8) and the sampling settings.
    t0 = g1["ids"][0]
    e(cmd="restore", name="A")
    e(cmd="prefill", ids=[t0], path="chunk8")
    f = os.path.join(tmp, "l3.bin")
    e(cmd="logits", k=5, dump=os.path.basename(f))
    lp = logsoftmax_file(f)
    os.remove(f)
    TK, TEMP = 20, 1.0
    top = sorted(range(len(lp)), key=lambda i: -lp[i])[:TK]
    m = max(lp[i] / TEMP for i in top)
    w = {i: math.exp(lp[i] / TEMP - m) for i in top}
    z = sum(w.values())
    p = {i: v / z for i, v in w.items()}
    tv = {}
    for arm, mt in (("plain", 0), ("mtp", 1)):
        cnt, acc, dr, kept, n = {}, 0, 0, 0, 0
        while kept < dist_n and n < 5 * dist_n:
            e(cmd="restore", name="A")
            r = e(cmd="generate", max_tokens=2, temperature=TEMP, top_k=TK, seed=1000 + n, mtp=mt)
            n += 1
            if r["ids"][0] != t0 or len(r["ids"]) < 2:
                continue
            kept += 1
            cnt[r["ids"][1]] = cnt.get(r["ids"][1], 0) + 1
            acc += r.get("spec_accepted", 0)
            dr += r.get("spec_drafted", 0)
        tv[arm] = 0.5 * sum(abs(cnt.get(i, 0) / max(kept, 1) - p.get(i, 0.0)) for i in set(cnt) | set(p))
        res["mtp"][f"dist_{arm}"] = {"tv": tv[arm], "drafted": dr, "accepted": acc, "n": kept, "runs": n}
    ent = -sum(v * math.log(v) for v in p.values())
    check("mtp_sample_distribution", tv["mtp"] < max(2 * tv["plain"], 0.08),
          f"TV(mtp, exact) {tv['mtp']:.4f} vs TV(plain, exact) {tv['plain']:.4f}, n={res['mtp']['dist_mtp']['n']}/{res['mtp']['dist_mtp']['runs']}, p entropy {ent:.2f} nats, "
          f"draft accepted {res['mtp']['dist_mtp']['accepted']}/{res['mtp']['dist_mtp']['drafted']}")
    # the default (no mtp, no spec: fast exact decoding) drafts with the MTP head and gives the plain greedy tokens
    e(cmd="restore", name="A")
    r = e(cmd="generate", max_tokens=G, temperature=0, _default=True)
    res["mtp"]["default"] = sums([r])
    check("mtp_default_same_greedy", r["ids"] == g1["ids"] and r["spec_drafted"] > 0,
          f"accepted {r['spec_accepted']}/{r['spec_drafted']}")
    for n in (16, 64, len(A)):
        mtp_branch_check(e, A[:n], B, G, res, check)


def mtp_branch_check(e, P, B, G, res, check):
    """Copy-on-write with the MTP head: snapshot s1 after P, branch X, snapshot s2, restore s1, branch Y over the same
    positions, restore s2, then draft with mtp=2. Every round (drafts accepted, in stream event sizes), the counts and
    the tokens equal a run that reached s2's state without the detour. The MTP layer's entry at len(P) - 1 waits for
    the token at len(P), so Y rewrites it: s2 must keep its own copy. Greedy, and sampled with three seeds (sampled
    acceptance depends on the draft probabilities, so it shows a changed entry more often than greedy drafts do)."""
    gx = 8
    arms = {"greedy": dict(temperature=0)}
    for sd in (7, 8, 9):
        arms[f"sampled{sd}"] = dict(temperature=0.8, top_p=0.95, top_k=40, seed=sd)
    keys = ("ids", "spec_drafted", "spec_accepted", "passes", "drafted_at", "accepted_at")

    def tail(kw):
        r = e.stream(max_tokens=G, mtp=2, **kw)
        return {**{k: r[k] for k in keys}, "rounds": [len(ev) for ev in r["_events"]]}

    want, got, X = {}, {}, None
    for arm, kw in arms.items():  # P, then X, then the drafted tail: no detour
        e(cmd="reset")
        e(cmd="prefill", ids=P)
        X = e(cmd="generate", max_tokens=gx, temperature=0)["ids"]
        want[arm] = tail(kw)
    Y = list(reversed(B))[:32]
    if Y[0] == X[0]:
        Y = Y[1:]
    for arm, kw in arms.items():
        e(cmd="reset")
        e(cmd="prefill", ids=P)
        e(cmd="snapshot", name="s1")
        x = e(cmd="generate", max_tokens=gx, temperature=0)["ids"]
        e(cmd="snapshot", name="s2")
        e(cmd="restore", name="s1")
        e(cmd="prefill", ids=Y)
        e(cmd="generate", max_tokens=8, temperature=0)
        e(cmd="restore", name="s2")
        got[arm] = {**tail(kw), "x": x}
        e(cmd="drop", name="s1")
        e(cmd="drop", name="s2")
    res["mtp"][f"branch_{len(P)}"] = {"want": want, "got": got}
    for arm in arms:
        g, w = got[arm], want[arm]
        same = g["x"] == X and all(g[k] == w[k] for k in (*keys, "rounds"))
        check(f"mtp_branch_restore_{arm}_{len(P)}", same,
              f"accepted {g['spec_accepted']}/{g['spec_drafted']} vs fresh {w['spec_accepted']}/{w['spec_drafted']}, "
              f"rounds equal {g['rounds'] == w['rounds']}")


def preset_checks(e, A, G, SG, g1, stop, j, info, res, check, preset):
    """8. Presets. g1: plain greedy after A; stop = g1[j]."""
    st = info.get("settings") or {}
    check("preset_info", info.get("preset") == preset and st.get("ctx") == info["ctx"] and st.get("kv_bits") == info["kv_bits"]
          and {"draft", "draft_max", "exact", "overrides", "why"} <= set(st), f"{info.get('preset')} {st.get('draft')}")
    bad = e(cmd="generate", max_tokens=1, draft="fast", _expect_fail=True)
    check("preset_draft_field_checked", not bad["ok"])
    # "default": a generate that names no drafter (the engine's default, the preset's drafter); "none": plain
    want = st.get("draft", "none")
    if preset == "none" and want == "none":  # no preset to name a drafter: the engine's own rule, as info gives it
        want = "mtp" if info.get("mtp_default") else "dflash" if info.get("dflash_default") else "none"
    arms = [("preset", {"draft": "preset"}, want), ("default", {"_default": True}, want), ("none", {"draft": "none"}, "none")]
    arms += [("dflash", {"dflash": 3}, "dflash")] if info.get("dflash") else []
    # the engine's widest drafting (Qwen4 7, Muse Glimmer 15) is a valid request value
    arms += [("dflash_max", {"dflash": info["dflash_default"]}, "dflash")] if info.get("dflash_default", 0) > 3 else []
    res["preset"] = {"name": info.get("preset"), "settings": st}
    for name, kw, want in arms:
        e(cmd="restore", name="A")
        half = G // 2
        r1 = e(cmd="generate", max_tokens=half, temperature=0, **kw)
        r2 = e(cmd="generate", max_tokens=G - half, temperature=0, **kw)
        check(f"{name}_drafter", r1.get("draft", want) == want, f"{r1.get('draft')}, want {want}")
        check(f"{name}_same_greedy", r1["ids"] + r2["ids"] == g1["ids"],
              f"{r1.get('draft')} drafted {r1['spec_drafted'] + r2['spec_drafted']} accepted {r1['spec_accepted'] + r2['spec_accepted']}")
        e(cmd="restore", name="A")
        r1 = e(cmd="generate", max_tokens=G // 3, temperature=0)
        r2 = e(cmd="generate", max_tokens=G - G // 3, temperature=0, **kw)
        check(f"{name}_after_plain", r1["ids"] + r2["ids"] == g1["ids"])
        e(cmd="restore", name="A")
        r1 = e(cmd="generate", max_tokens=G, temperature=0, stop_ids=[stop], **kw)
        r2 = e(cmd="generate", max_tokens=G - j - 1, temperature=0)
        check(f"{name}_stop_then_plain", r1["finish"] == "stop" and r1["ids"] + r2["ids"] == g1["ids"])
    samp = dict(temperature=1.0, top_p=0.95, top_k=20, max_tokens=SG)
    s = []
    for seed in (1, 1, 2, 3):
        e(cmd="restore", name="A")
        s.append(e(cmd="generate", seed=seed, draft="preset", **samp))
    check("preset_sample_seed_reproducible", s[0]["ids"] == s[1]["ids"], s[0].get("draft"))
    plain = []
    for seed in (1, 2, 3):
        e(cmd="restore", name="A")
        plain.append(e(cmd="generate", seed=seed, **samp))

    def tps(rs):
        return round(sum(r["predicted_n"] for r in rs) / sum(r["predicted_ms"] for r in rs) * 1e3, 2)
    e(cmd="restore", name="A")
    gp = e(cmd="generate", max_tokens=SG, temperature=0)
    e(cmd="restore", name="A")
    gd = e(cmd="generate", max_tokens=SG, temperature=0, draft="preset")
    check("preset_long_same", gp["ids"] == gd["ids"], f"{len(gp['ids'])} tokens")
    res["preset"].update(greedy_plain_tps=tps([gp]), greedy_preset_tps=tps([gd]), sampled_plain_tps=tps(plain),
                         sampled_preset_tps=tps(s[1:]))
    print(f"[INFO] plain -> preset drafts: greedy {tps([gp])} -> {tps([gd])} tok/s, sampled {tps(plain)} -> {tps(s[1:])} tok/s",
          file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--exe", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "eryth"))
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--split", type=float, default=0.75)
    ap.add_argument("--stream-gen", type=int, default=256, help="tokens for the streamed vs plain decode speed check")
    ap.add_argument("--mtp-weights", help="MTP head file: also run the MTP checks (7)")
    ap.add_argument("--preset", default="none", help="start the engine with this preset (default none: the engine without presets)")
    ap.add_argument("--dflash", help="DFlash drafter dir: also run the DFlash checks (8)")
    ap.add_argument("--only-preset", action="store_true", help="skip the MTP distribution checks (7): a shorter run for (8)")
    ap.add_argument("--no-spec", action="store_true", help="skip the prompt-lookup checks (5 and its streamed case): "
                    "engines without spec (Muse Glimmer)")
    ap.add_argument("--engine-args", default="", help="more `eryth serve` options, space-separated (e.g. \"--fast-verify 0\")")
    ap.add_argument("--dist-n", type=int, default=600, help="sampled runs per arm in the MTP distribution check")
    a = ap.parse_args()
    ids = [int(x) for x in open(a.ids).read().replace(",", " ").split()]
    k = int(len(ids) * a.split)
    A, B = ids[:k], ids[k:]
    G = a.gen
    tmp = tempfile.mkdtemp(prefix="serve_test_")
    e = Engine(a.exe, a.model, a.ctx, ["--dump-dir", tmp, "--preset", a.preset] + (["--mtp-weights", a.mtp_weights] if a.mtp_weights else []) +
               (["--dflash", a.dflash] if a.dflash else []) + a.engine_args.split())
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
    e(cmd="logits", k=5, dump=os.path.basename(fa))
    ga = e(cmd="generate", max_tokens=G, temperature=0)
    e(cmd="reset")
    rb_ = e(cmd="prefill", ids=ids, path="batched")
    res["prefill_batched"] = {"n": rb_["prompt_n"], "ms": rb_["prompt_ms"], "tps": rb_["prompt_tps"]}
    fb = os.path.join(tmp, "lb.bin")
    e(cmd="logits", k=5, dump=os.path.basename(fb))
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
    # O(1) nats through bf16 expert near-ties, so this is reported, not asserted (docs/correctness.md "Prefill exactness")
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
    e(cmd="logits", k=5, dump=os.path.basename(f1))
    e(cmd="snapshot", name="AB")
    h1 = e(cmd="generate", max_tokens=G, temperature=0)
    e(cmd="restore", name="A")
    e(cmd="prefill", ids=B)
    f2 = os.path.join(tmp, "l2.bin")
    e(cmd="logits", k=5, dump=os.path.basename(f2))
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
    # a position no snapshot holds: an engine that can rewind (info "rewind") goes back to it, any other refuses
    if info.get("rewind", 0) >= G:
        rw = e(cmd="truncate", n=len(A) + 3)
        check("truncate_rewinds", rw.get("rewound") and rw["n_tokens"] == len(A) + 3)
        e(cmd="prefill", ids=g1["ids"][3:4])
        g5 = e(cmd="generate", max_tokens=G - 4, temperature=0)
        check("rewind_same_greedy", g5["ids"] == g1["ids"][4:])
        bad = e(cmd="truncate", n=len(A) + G + 1, _expect_fail=True)
    else:
        bad = e(cmd="truncate", n=len(A) + 3, _expect_fail=True)
    check("truncate_rejects_other", not bad["ok"])
    # 5. prompt-lookup speculation (spec=3) emits the plain greedy tokens and leaves the same state
    if not a.no_spec:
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
    # 6. streaming: events add up to the reply, the reply equals the plain one; cancel keeps the state exact
    def flat(r):
        return [t for ev in r["_events"] for t in ev]

    e(cmd="restore", name="A")
    sg = e.stream(max_tokens=G, temperature=0)
    check("stream_greedy_same", sg["ids"] == g1["ids"] and flat(sg) == sg["ids"],
          f"{len(sg['_events'])} events for {len(sg['ids'])} tokens")
    check("stream_one_token_per_event", all(len(ev) == 1 for ev in sg["_events"]))
    if not a.no_spec:
        e(cmd="restore", name="A")
        sp = e.stream(max_tokens=G, temperature=0, spec=3)
        check("stream_spec_same", sp["ids"] == g1["ids"] and flat(sp) == sp["ids"],
              f"{len(sp['_events'])} events, sizes {[len(x) for x in sp['_events']][:12]}")
    e(cmd="restore", name="A")
    ss = e.stream(max_tokens=G, temperature=0.8, top_p=0.95, top_k=40, min_p=0.05, seed=1234)
    check("stream_sampled_same", ss["ids"] == s1["ids"] and flat(ss) == ss["ids"])
    e(cmd="restore", name="A")
    sst = e.stream(max_tokens=G, temperature=0, stop_ids=[stop])
    check("stream_stop_ids", sst["finish"] == "stop" and sst["ids"] == g1["ids"][: j + 1] and flat(sst) == sst["ids"])
    e(cmd="restore", name="A")
    sc = e.stream(max_tokens=G, temperature=0, cancel_after=5)
    nc = len(sc["ids"])
    check("stream_cancel", 5 <= nc < G and sc["finish"] == "length" and sc["ids"] == g1["ids"][:nc]
          and flat(sc) == sc["ids"] and sc["_ack"] == {"ok": True} and sc["n_tokens"] == len(A) + nc,
          f"stopped after {nc} tokens, ack {sc['_ack']}")
    cc = e(cmd="generate", max_tokens=G - nc, temperature=0)
    check("stream_cancel_continue", sc["ids"] + cc["ids"] == g1["ids"])
    ca = e(cmd="cancel")                              # a stray cancel is a no-op
    check("cancel_noop", ca == {"ok": True, "_client_ms": ca["_client_ms"]} and e(cmd="info")["n_tokens"] == len(A) + G)
    # speed: plain vs streamed greedy decode of --stream-gen tokens from the same state
    SG = a.stream_gen
    e(cmd="restore", name="A")
    pl = e(cmd="generate", max_tokens=SG, temperature=0)
    e(cmd="restore", name="A")
    sl = e.stream(max_tokens=SG, temperature=0)
    t = sl["_t"]
    n_after_first = len(flat(sl)) - len(sl["_events"][0])
    res["stream"] = {"n": len(sl["ids"]), "plain_tps": pl["predicted_tps"], "stream_tps": sl["predicted_tps"],
                     "stream_client_tps": n_after_first / ((t[-1] - t[0]) / 1e3) if len(t) > 1 and t[-1] > t[0] else None,
                     "first_event_ms": t[0], "events": len(t), "cancel_tokens": nc}
    check("stream_long_same", sl["ids"] == pl["ids"])
    print(f"[INFO] decode {SG} tokens: plain {pl['predicted_tps']:.2f} tok/s, streamed {sl['predicted_tps']:.2f} tok/s "
          f"(client-side {res['stream']['stream_client_tps']:.2f}), first event after {t[0]:.1f} ms", file=sys.stderr)
    preset_checks(e, A, G, SG, g1, stop, j, info, res, check, a.preset)
    if info["mtp"] and not a.only_preset:
        mtp_checks(e, A, B, G, g1, h1, stop, j, tmp, res, check, a.dist_n)
        e(cmd="restore", name="A")  # 7. streamed MTP: per-round events add up to the non-streamed greedy ids
        sm = e.stream(max_tokens=G, temperature=0, mtp=1)
        check("stream_mtp_same", sm["ids"] == g1["ids"] and flat(sm) == sm["ids"],
              f"{len(sm['_events'])} events, sizes {[len(x) for x in sm['_events']][:12]}")

    e(cmd="drop", name="A")
    info = e(cmd="info")
    check("drop", info["snapshots"] == ["AB"], str(info["snapshots"]))
    # a field of the wrong type is an error that leaves the state as it was, never a silent default
    wt = [e(cmd="generate", max_tokens=4, _expect_fail=True, **{k: v})
          for k, v in (("temperature", "x"), ("top_p", "1"), ("min_p", [0]), ("stream", "yes"))]
    check("generate_wrong_types_refused", all(not w["ok"] for w in wt) and e(cmd="info")["n_tokens"] == info["n_tokens"],
          "; ".join(w.get("error", "") for w in wt))
    e.close()
    # info with a long model name (the directory's name): one valid JSON line
    long_dir = os.path.join(tmp, "m" * 250)
    os.symlink(os.path.abspath(a.model), long_dir)
    e2 = Engine(a.exe, long_dir, a.ctx, ["--exact-plain", "--quiet"])
    try:
        li = e2(cmd="info")
        check("info_long_model_name", li.get("model") == "m" * 250, f"model name of {len(li.get('model', ''))} chars")
    except json.JSONDecodeError as x:
        check("info_long_model_name", False, f"not JSON: {x}")
    e2.p.kill()
    e2.p.wait()
    os.remove(long_dir)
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
