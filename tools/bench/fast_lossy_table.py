#!/usr/bin/env python3
"""Tables and the data file for docs/presets.md "fast-lossy", from tools/bench/fast_lossy.sh output directories.

  fast_lossy_table.py --jsonl OUT.jsonl RUN_DIR...
  fast_lossy_table.py --rescrub FILE.jsonl   (apply the scrub below to a published data file, saying what changed)

Each RUN_DIR is one fast_lossy.sh OUT (results.jsonl, quality.jsonl, ident/, streams/). Per machine, weights and
config: decode tok/s as the median of the clean rows (not contended, with decode_tps; min-max and n beside it), the
change against balanced's median at the same length, tokens identical to --exact-plain before the first difference
(the smallest over the rows), and agree = positions of the config's first stream where plain greedy decoding picks
the same token (exact-plain teacher-forced on it), and how many repeats gave the first repeat's stream. Energy rows
(tag CONFIG-energy-rN): tokens per joule of the whole row (load, warm-up, prefill, decode: SMC system power over the
row, machine_state energy_j), median (min-max, n) of the rows that have an energy reading, with the decode share of
the row's time. Identity: the default preset's 256 tokens and 64-row top-5 dump of the new build against the OLD
build, byte for byte. Repeat: tools/lossy_repeat.py results (repeat.jsonl). --jsonl writes every speed and energy
row, quality row, repeat result and identity result; local paths and our own command lines are cut to file and
program names, and the rows' local state directories are left out.
"""
import argparse
import filecmp
import glob
import json
import os
import re
import statistics


def program(cmd):
    """A command line's program name: "tools/bench.sh label env eryth --model ..." -> "bench.sh"."""
    return os.path.basename(cmd.split()[0]) if isinstance(cmd, str) and cmd.split() else cmd


def scrub(o, other=False, names=False, own=False):
    """Local paths in a row (stream files) become their last component, our own processes' command lines (own_procs,
    own_helpers) their program names, and other processes in the contention evidence (foreign_* and *_evidence: their
    command lines, and their names where a foreign_* map is keyed by name) become "other process". state_dir (a local
    directory) is left out: the data file is published."""
    if isinstance(o, dict) and not other and not own:
        o = {k: v for k, v in o.items() if k != "state_dir"}
    if isinstance(o, dict):
        if own:
            return {k: scrub(v, own=True) for k, v in o.items()}
        named = [k for k in o if not k.isdigit()] if names else []
        return {(f"other process {named.index(k) + 1}" if k in named else k):
                scrub(v, other or k.endswith("_evidence") or k.startswith("foreign_") and not k.endswith("_rule"),
                      k.startswith("foreign_"), k in ("own_procs", "own_helpers"))
                for k, v in o.items()}
    if isinstance(o, list):
        return [scrub(v, other, own=own) for v in o]
    if isinstance(o, str):
        if other:
            return "other process"
        if own:
            return program(o)
        return re.sub(r"(?:~|/Users|/Volumes|/private|/var/folders|/tmp)/\S*", lambda m: os.path.basename(m.group(0).rstrip("/")) or "-", o)
    return o


def selftest():
    """scrub: what a published row keeps of local paths and command lines"""
    r = scrub({"state_dir": ".scratch/state/x", "ref_tokens": "/Users/a/run/streams/plain_2048.ids",
               "rowguard": {"own_procs": [[1, "tools/bench.sh b-2048-r1 env eryth --model /Users/a/m", 0.0, 14.0],
                                          [2, "/Applications/Xcode.app/Contents/Python tools/machine_state.p", 1.1, 2.0]],
                            "own_helpers": {"3": ["/System/Library/Frameworks/Metal.framework/X/MTLCompilerService", 1]},
                            "foreign_cpu": {"9": ["python3 /Users/b/secret.py", 7.0, 9, 3.0]}}})
    want = {"ref_tokens": "plain_2048.ids",
            "rowguard": {"own_procs": [[1, "bench.sh", 0.0, 14.0], [2, "Python", 1.1, 2.0]],
                         "own_helpers": {"3": ["MTLCompilerService", 1]},
                         "foreign_cpu": {"9": ["other process", 7.0, 9, 3.0]}}}
    assert r == want, r
    print("fast_lossy_table selftest: ok")


def rows(path):
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--jsonl")
    ap.add_argument("--rescrub")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.rescrub:
        old = rows(a.rescrub)
        new = [scrub(r) for r in old]
        changed = sum(o != n for o, n in zip(old, new))
        cut = sum("state_dir" in o for o in old)
        with open(a.rescrub + ".tmp", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in new)
        os.replace(a.rescrub + ".tmp", a.rescrub)
        print(f"{a.rescrub}: {changed} of {len(old)} rows changed; state_dir left out of {cut}; "
              f"own command lines cut to program names")
        return
    out = []
    for run in a.runs:
        res = rows(os.path.join(run, "results.jsonl"))
        qual = rows(os.path.join(run, "quality.jsonl"))
        reps = rows(os.path.join(run, "repeat.jsonl"))
        good = [r for r in res if not r.get("contended") and r.get("decode_tps")]
        clean = [r for r in good if "-energy-" not in r["tag"]]
        energy = [r for r in good if "-energy-" in r["tag"]]
        if not clean:
            print(f"{run}: no clean rows")
            continue
        machine, bits = clean[0]["machine"], clean[0]["bits"]
        ident = []
        for f in sorted(glob.glob(os.path.join(run, "ident", "new-*"))):
            if not f.endswith((".ids", ".txt")):
                continue
            old = f.replace("/new-", "/old-")
            ident.append({"kind": "fast-lossy-identity", "machine": machine, "bits": bits, "file": os.path.basename(f)[4:],
                          "identical": os.path.exists(old) and os.path.getsize(f) > 0 and filecmp.cmp(f, old, shallow=False)})
        def cfg(r):
            return r["tag"].split("/")[-1].rsplit("-", 2)[0]
        lens = sorted({r["prompt_length"] for r in clean})
        cfgs = list(dict.fromkeys(cfg(r) for r in clean))
        med = {}
        for c in cfgs:
            for L in lens:
                v = sorted(r["decode_tps"] for r in clean if cfg(r) == c and r["prompt_length"] == L)
                if v:
                    med[c, L] = (statistics.median(v), v[0], v[-1], len(v),
                                 min(r.get("tokens_matched_vs_ref", -1) for r in clean if cfg(r) == c and r["prompt_length"] == L))
        print(f"\n{machine}, {bits}-bit")
        print("identity of the default preset with the old build: " +
              (", ".join(f"{i['file']} {'identical' if i['identical'] else 'DIFFERS'}" for i in ident) or "not run"))
        head = "| config | " + " | ".join(f"{L // 1024}K tok/s | vs balanced | first diff | agree" for L in lens) + " |"
        print(head)
        print("|" + "---|" * (1 + 4 * len(lens)))
        for c in cfgs:
            cells = []
            for L in lens:
                if (c, L) not in med:
                    cells += ["", "", "", ""]
                    continue
                m, lo, hi, n, fd = med[c, L]
                b = med.get(("balanced", L))
                q = next((x for x in qual if x["config"] == c and x["length"] == L), None)
                cells += [f"{m:.1f} ({lo:.1f}-{hi:.1f}, n {n})", f"{(m / b[0] - 1) * 100:+.1f}%" if b else "",
                          str(fd), f"{q['agree']}/{q['rows']} (same {q['repeats_same_stream']}/{q['repeats']})" if q else ""]
            print(f"| {c} | " + " | ".join(cells) + " |")
        if energy:
            print("\ntokens per joule, whole row (2K prompt, long decode): config | tok/J median (min-max, n) | vs balanced"
                  " | decode share of row time | rows without an energy reading")
            ej = {}
            for c in dict.fromkeys(cfg(r) for r in energy):
                rs = [r for r in energy if cfg(r) == c]
                v = sorted(r["gen"] / r["machine_state"]["energy_j"] for r in rs if (r["machine_state"] or {}).get("energy_j"))
                sh = [r["decode_s"] / r["rowguard"]["run_s"] for r in rs if r.get("rowguard", {}).get("run_s")]
                ej[c] = (statistics.median(v), v[0], v[-1], len(v)) if v else None
                b = ej.get("balanced")
                tpj = f"{ej[c][0]:.3f} ({ej[c][1]:.3f}-{ej[c][2]:.3f}, n {ej[c][3]})" if ej[c] else "none"
                vs = f"{(ej[c][0] / b[0] - 1) * 100:+.1f}%" if ej[c] and b else ""
                share = f"{min(sh):.0%}-{max(sh):.0%}" if sh else ""
                print(f"| {c} | {tpj} | {vs} | {share} | {len(rs) - (ej[c][3] if ej[c] else 0)} |")
        for x in reps:
            print(f"repeat {x.get('config')}: CLI same {x['cli']['same']} (draft {x['cli']['draft']}, dflash_adaptive "
                  f"{x['cli']['dflash_adaptive']}, first diff {x['cli']['matched_first']})" +
                  (f", serve same {x['serve']['same']}" if x.get("serve") else ""))
        # the tag's machine label (TAG in fast_lossy.sh) becomes the chip, as in the row's machine field
        chip = "".join(machine.split(", ")[1].split(" (")[0].lower().split()[1:])  # "Apple M4 Max (...)" -> m4max
        for r in res:
            out.append({**r, "config": cfg(r), "tag": f"fast-lossy-{chip}-{bits}bit/" + r["tag"].split("/")[-1]})
        out += [{**q, "machine": machine, "bits": bits} for q in qual] + ident
        out += [{**x, "machine": machine, "bits": bits} for x in reps]
    if a.jsonl:
        with open(a.jsonl, "w") as f:
            for r in out:
                f.write(json.dumps(scrub(r)) + "\n")


if __name__ == "__main__":
    main()
