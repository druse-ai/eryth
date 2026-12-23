#!/usr/bin/env python3
"""Muse Glimmer: a rewind after a restored snapshot gives a fresh prefill's logits, or is refused (docs/protocol.md).

  glimmer_rewind_check.py --exe build/eryth --model DIR --ids FILE [--engine-args "..."]

The local layers keep the last 4,096 positions in a ring, so a state that was rewound still holds rows written past its
end, and a snapshot of it does too. Per case, through `eryth serve`: write past the ring's end, rewind, snapshot, restore
(after another prompt overwrote the live state), rewind again, prefill new tokens. Either the engine refuses the second
rewind (the server then prefills the whole prompt), or the full next-token logits must be the bytes of a fresh prefill
of the same tokens. FILE: at least 6,400 token ids. Cases: rows of a long prompt, rows of rejected drafts (needs the
drafter), and two rewinds that must be allowed: a short one, and one of a snapshot that nothing was written past.
Prints one JSON line per case; exits 1 when any fails.
"""
import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import Engine  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--engine-args", default="")
    ap.add_argument("--case", help="only this one")
    a = ap.parse_args()
    T = [int(x) for x in open(a.ids).read().split()]
    if len(T) < 6400:
        sys.exit(f"{a.ids}: {len(T)} ids, need 6400")
    tmp = tempfile.TemporaryDirectory()
    e = Engine(a.exe, a.model, 16384, ["--quiet", "--dump-dir", tmp.name] + a.engine_args.split())
    info = e(cmd="info")
    back = info["rewind"]

    def logits():
        e(cmd="logits", k=1, dump="l.bin")
        with open(os.path.join(tmp.name, "l.bin"), "rb") as f:
            return f.read()

    def fresh(ids):
        e(cmd="reset")
        e(cmd="prefill", ids=ids)

    # the state each case snapshots: (its tokens, how far the second rewind goes, must that rewind be allowed)
    def long_prompt():
        fresh(T[:4500])
        e(cmd="truncate", n=2500)
        e(cmd="prefill", ids=T[2500:2501])
        return T[:2501], 2400, False

    def long_prompt_near():
        return *long_prompt()[:1], 2460, True

    def drafts():
        # after a passage said ten times the reply runs in a loop, which is drafted well, in wide rounds. A cancel ends
        # one at its first token, and the rows of its other drafts stay in the ring. The rewind goes as far back as
        # the snapshot's own length allows
        fresh(T[:3800] + T[6000:6040] * 10)
        loop = T[:3800] + T[6000:6040] * 10 + e(cmd="generate", max_tokens=60, temperature=0)["ids"]
        e(cmd="snapshot", name="p")
        for k in range(16, 40):
            e(cmd="restore", name="p")
            r = e.stream(cancel_after=k, max_tokens=400, temperature=0, dflash=15)
            unused = r["spec_drafted"] - r["spec_accepted"]
            if unused >= 4 and r["n_tokens"] < len(loop) + 400:
                return loop + r["ids"], r["n_tokens"] - back, False
        sys.exit("drafts: no reply left 4 drafts unused")

    def nothing_past():
        fresh(T[:4000])
        return T[:4000], 2400, True

    cases = [long_prompt, long_prompt_near, nothing_past] + ([drafts] if info.get("dflash") else [])
    ok = True
    for case in [c for c in cases if a.case in (None, c.__name__)]:
        ids, n, must = case()
        e(cmd="snapshot", name="a")
        fresh(T[-1500:])  # another prompt in between
        e(cmd="restore", name="a")
        r = e(cmd="truncate", n=n, _expect_fail=True)
        row = {"case": case.__name__, "snapshot_n": len(ids), "rewind_to": n, "refused": not r["ok"]}
        if r["ok"]:
            new = T[5000:5008]
            e(cmd="prefill", ids=new)
            got = logits()
            fresh(ids[:n] + new)
            row["same_logits"] = got == logits()
        row["pass"] = row["same_logits"] if r["ok"] else not must
        ok &= row["pass"]
        print(json.dumps(row), flush=True)
        e(cmd="drop", name="a")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
