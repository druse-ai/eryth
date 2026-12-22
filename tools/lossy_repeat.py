#!/usr/bin/env python3
"""A temperature-0 request gives the same tokens on every run, with a lossy preset too (docs/presets.md "fast-lossy").
GPU work: run it inside the GPU lock (`lockf -k ~/.cache/gpu.lock tools/lossy_repeat.py ...`). Stdlib only.

  lossy_repeat.py --model DIR --ids FILE [--exe build/eryth] [--preset fast-lossy] [--reps 3] [--gen 256]
                  [--ctx N] [--skip-cli] [--skip-serve] [--skip-history] [--skip-split] [-- EXTRA ENGINE ARGS]

CLI: REPS runs of `eryth --preset P --gen G`, each its own process; every stream must equal the first.
serve: one `eryth serve --preset P` process: prefill the prompt, snapshot it, then REPS greedy generates with the
preset's drafts ("draft": "preset"), each after restoring the snapshot, and one after a reset and a new prefill; every
reply must equal the first.
history: in the same serve process, a conversation whose first reply stays in the live state (as `eryth server
--cache-generated` keeps it), then a temperature-0 reply; once after each of two older requests. For every way to
decode the first reply (sampled, prompt lookup, undrafted, each drafter loaded) and every drafter loaded for the last
one, the last reply must not depend on the older request. No drafter loaded is an error.
margin (fast-lossy without --fast-accept): a request with another MTP chain length than the preset's, which nobody
timed, decodes as `"draft": "none"` does.
split: in the same serve process, a prompt prefilled in one call against the same prompt continued from a snapshot of
its first part, with another reply generated in between (as `eryth server` reuses the previous prompt), both through
the batched path. For every drafter loaded, 48 prompts cut 1, 2 and 9 tokens before their end give the same tokens.
With a margin (`settings.lossy`) the drafts offered and kept at each position are the same too. Without one they may
differ: the decode kernels write the MTP entry of a cached prefix's last token, which cannot change the tokens.
history and split need a prompt file of at least 3,600 tokens (their prompts are cut from it).
Each row and `info` must report the preset asked for and `settings.lossy`. The environment passes through,
so `QW_DFADAPT=1` (DFlash's adaptive width with a margin) is the control that can differ. With `--preset fast-lossy`
the rows must be lossy: at 8 bits, where `balanced` drafts with DFlash, or on an M5 without tensor ops, the preset
sets no margin, so add `-- --fast-accept 2` there (a 16K prompt wraps the DFlash drafter's 2,048-slot KV ring, which
a restore must give back).
Prints one JSON line (the streams' agreement, what drafted, tok/s); exit 0 only when every check passed.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile


def is_lossy(settings, where):
    """settings.lossy, which decides what must agree: an engine that does not report it is an error"""
    v = (settings or {}).get("lossy")
    if not isinstance(v, bool):
        sys.exit(f"{where}: settings.lossy is {json.dumps(v)}, not true or false")
    return v


def cli_runs(a, extra, tmp):
    out = []
    for i in range(a.reps):
        ids = os.path.join(tmp, f"cli{i}.ids")
        cmd = [a.exe, "--model", a.model, "--ids", a.ids, "--gen", str(a.gen), "--quiet", "--results", "-",
               "--out", ids, "--preset", a.preset] + (["--ctx", str(a.ctx)] if a.ctx else []) + extra
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not p.stdout.strip():
            sys.exit(f"CLI run {i} failed ({p.returncode}): {p.stderr[-2000:]}")
        row = json.loads(p.stdout.strip().splitlines()[-1])
        is_lossy(row.get("settings"), f"CLI run {i}")
        out.append({"ids": open(ids).read().split(), "row": row})
    return out


class Serve:
    def __init__(self, a, extra):
        cmd = [a.exe, "serve", "--model", a.model, "--preset", a.preset, "--quiet"] + \
              (["--ctx", str(a.ctx)] if a.ctx else []) + extra
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def __call__(self, **req):
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            sys.exit(f"serve exited (cmd {req.get('cmd')})")
        r = json.loads(line)
        if not r.get("ok"):
            sys.exit(f"serve {req.get('cmd')} failed: {r}")
        return r

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=120)


HISTORY_TOKENS = 3600  # base 600, follow-up 32, two older requests of 1,400: longer than base + reply + follow-up


def first_diff(x, y):
    return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))


def loaded_drafters(info):
    """a greedy generate per drafter the engine has loaded; MTP at the preset's chain length"""
    st = info.get("settings") or {}
    out = {}
    if info.get("dflash"):
        out["dflash"] = dict(cmd="generate", temperature=0, dflash=3)
    if info.get("mtp"):
        out["mtp"] = dict(cmd="generate", temperature=0, mtp=st.get("draft_max") if st.get("draft") == "mtp" else 1)
    return out


SPLIT_N, SPLIT_LEN, SPLIT_CUTS, SPLIT_GEN = 48, 320, (1, 2, 9), 24


def split_runs(e, info, prompt):
    out = []
    keys = ("ids", "drafted_at", "accepted_at") if is_lossy(info.get("settings"), "serve info") else ("ids",)
    step = (len(prompt) - SPLIT_LEN) // SPLIT_N
    for name, req in loaded_drafters(info).items():
        diff = []
        for i in range(SPLIT_N):
            p = prompt[i * step:i * step + SPLIT_LEN]
            e(cmd="reset")
            e(cmd="prefill", ids=p, path="batched")
            whole = e(max_tokens=SPLIT_GEN, **req)
            for cut in SPLIT_CUTS:
                e(cmd="reset")
                e(cmd="prefill", ids=p[:-cut], path="batched")
                e(cmd="snapshot", name="split")
                e(max_tokens=4, **req)
                e(cmd="restore", name="split")
                e(cmd="prefill", ids=p[-cut:], path="batched")
                r = e(max_tokens=SPLIT_GEN, **req)
                if any(r[k] != whole[k] for k in keys):
                    diff.append({"prompt": i, "cut": cut, "ids_same": r["ids"] == whole["ids"],
                                 "first_diff": first_diff(r["ids"], whole["ids"]),
                                 "accepted_at": [whole["accepted_at"], r["accepted_at"]]})
        out.append({"drafter": name, "drafted": whole.get("draft"), "pairs": SPLIT_N * len(SPLIT_CUTS), "differ": diff})
    return out


def history_runs(e, info, prompt, gen):
    base, follow = prompt[:600], prompt[600:632]
    older = [prompt[-2800:-1400], prompt[-1400:]]
    greedy = dict(cmd="generate", temperature=0)
    drafters = loaded_drafters(info)
    first = {"sampled": dict(cmd="generate", temperature=0.8, seed=7), "lookup": dict(greedy, spec=3),
             "undrafted": dict(greedy, draft="none"), **drafters}
    out = []
    for s, req in drafters.items():
        for f in first:
            r1, r2 = [], []
            for ids in older:
                e(cmd="reset")
                e(cmd="prefill", ids=ids)
                e(max_tokens=16, **req)
                e(cmd="reset")
                e(cmd="prefill", ids=base)
                r1.append(e(max_tokens=160, **first[f]))
                e(cmd="prefill", ids=follow)
                r2.append(e(max_tokens=gen, **req))
            out.append({"first": f, "then": s, "drafted": [r1[0].get("draft"), r2[0].get("draft")],
                        "first_same": r1[0]["ids"] == r1[1]["ids"], "same": r2[0]["ids"] == r2[1]["ids"],
                        "first_diff": first_diff(r2[0]["ids"], r2[1]["ids"]), "tokens": len(r2[0]["ids"]),
                        "first_tps": [round(r["predicted_tps"], 1) for r in r1],
                        "tps": [round(r["predicted_tps"], 1) for r in r2]})
    return out


def serve_runs(a, extra, prompt):
    e = Serve(a, extra)
    info = e(cmd="info")
    is_lossy(info.get("settings"), "serve info")
    gen = dict(cmd="generate", max_tokens=a.gen, temperature=0, draft="preset")
    e(cmd="prefill", ids=prompt)
    e(cmd="snapshot", name="A")
    out = []
    for _ in range(a.reps):
        e(cmd="restore", name="A")
        out.append(e(**gen))
    e(cmd="reset")
    e(cmd="prefill", ids=prompt)
    out.append(e(**gen))
    own = None
    if a.preset == "fast-lossy" and "--fast-accept" not in extra and "QW_FASTACC" not in os.environ and info.get("mtp"):
        k = 3 if (info.get("settings") or {}).get("draft_max") != 3 else 2
        own = []
        for req in (dict(draft="none"), dict(mtp=k)):
            e(cmd="reset")
            e(cmd="prefill", ids=prompt)
            own.append(e(cmd="generate", max_tokens=a.gen, temperature=0, **req)["ids"])
    hist = None if a.skip_history else history_runs(e, info, prompt, a.gen)
    split = None if a.skip_split else split_runs(e, info, prompt)
    e.close()
    return info, out, hist, own, split


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--exe", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "eryth"))
    ap.add_argument("--preset", default="fast-lossy")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=0, help="default: the prompt length plus --gen plus 1,024")
    ap.add_argument("--skip-cli", action="store_true")
    ap.add_argument("--skip-serve", action="store_true", help="no serve process: no repeats there, no history")
    ap.add_argument("--skip-history", action="store_true")
    ap.add_argument("--skip-split", action="store_true")
    a = ap.parse_args(argv)
    if a.reps < 2:
        ap.error("--reps must be at least 2")
    prompt = [int(x) for x in open(a.ids).read().replace(",", " ").split()]
    if not (a.skip_serve or a.skip_history and a.skip_split) and len(prompt) < HISTORY_TOKENS:
        ap.error(f"{a.ids}: {len(prompt)} tokens; the history and split checks need {HISTORY_TOKENS} "
                 "(or --skip-history --skip-split)")
    if a.skip_cli and a.skip_serve:
        ap.error("--skip-cli and --skip-serve leave nothing to check")
    a.ctx = a.ctx or len(prompt) + a.gen + 1024
    res = {"kind": "lossy-repeat", "preset": a.preset, "reps": a.reps, "gen": a.gen, "ctx": a.ctx,
           "prompt_tokens": len(prompt), "extra": extra, "env": {k: os.environ[k] for k in sorted(os.environ)
                                                                  if k in ("QW_DFADAPT", "QW_FASTACC")}}
    ok = True
    want_lossy = a.preset == "fast-lossy"  # a repeat of exact output would pass without testing the margin
    if not a.skip_cli:
        with tempfile.TemporaryDirectory(prefix="lossy_repeat_") as tmp:
            c = cli_runs(a, extra, tmp)
        st = c[0]["row"].get("settings", {})
        res["cli"] = {"same": [r["ids"] == c[0]["ids"] for r in c], "tokens": len(c[0]["ids"]),
                      "machine": c[0]["row"].get("machine"), "bits": c[0]["row"].get("bits"),
                      "draft": st.get("draft"), "draft_max": st.get("draft_max"), "lossy": st.get("lossy"),
                      "fast_accept": st.get("fast_accept"), "dflash_adaptive": c[0]["row"].get("dflash_adaptive"), "fast_relaxed": [r["row"].get("fast_relaxed") for r in c],
                      "decode_tps": [r["row"].get("decode_tps") for r in c],
                      "matched_first": [next((i for i, (x, y) in enumerate(zip(r["ids"], c[0]["ids"])) if x != y),
                                             len(r["ids"])) for r in c]}
        ok &= all(res["cli"]["same"]) and all(r["row"].get("preset") == a.preset for r in c)
        if want_lossy and st.get("lossy") is not True:
            ok = False
            res["error"] = "fast-lossy set no margin here (8 bits, DFlash, or an M5 without tensor ops): add -- --fast-accept 2"
    if not a.skip_serve:
        info, s, hist, own, split = serve_runs(a, extra, prompt)
        res["serve"] = {"same": [r["ids"] == s[0]["ids"] for r in s], "tokens": len(s[0]["ids"]),
                        "draft": s[0].get("draft"), "lossy": (info.get("settings") or {}).get("lossy"),
                        "info_preset": info.get("preset"),
                        "tps": [round(r["predicted_n"] / r["predicted_ms"] * 1e3, 1) if r.get("predicted_ms") else None
                                for r in s]}
        ok &= all(res["serve"]["same"]) and info.get("preset") == a.preset
        ok &= not want_lossy or res["serve"]["lossy"] is True
        if own is not None:
            res["serve"]["untimed_chain_is_plain"] = own[0] == own[1]
            ok &= own[0] == own[1]
        if hist is not None:
            res["history"] = hist
            ok &= bool(hist) and all(h["first_same"] and h["same"] for h in hist)
        if split is not None:
            res["split"] = split
            ok &= bool(split) and not any(d["differ"] for d in split)
    res["ok"] = bool(ok)
    print(json.dumps(res))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
