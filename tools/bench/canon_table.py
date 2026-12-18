#!/usr/bin/env python3
"""Tables of the eryth 0.2.1 canonical rows, keyed by full configuration identity (review fix 2026-12-17: the earlier
tables grouped by a display name, so plain and speculative eryth could share a column).

  canon_table.py RESULTS.jsonl --host m4pro [--gen 128] [--phase A,B] [--kinds eryth,...] [--ledger LEDGER.md]

Rows: tag canon-0.2.1-<host>-2026-12-17*, merged by merge_canon.py (which writes `config`, `config_key`, clocks and
validity fields). One column per config_key (host, kind, path, binary, weights, KV, exact flags, drafter/policy, prompt
digest, ctx, requested gen, warm-up), one row per prompt length. Excluded, and listed in the ledger with the reason:
rows marked invalid (by run id), superseded or smoke, diagnostic kinds, rows without a config, rows whose prompt is not
L - 256 tokens (canonical ids; synthetic llama-bench / mometal bench rows are kept and their columns say so), and rows
whose generated count does not match the requested one. Per cell: the last attempt that is clean under
contended_effective (the bench flag OR the process-id rescan), prefill and decode from that same attempt; if none is
clean, the last attempt, marked with a dagger. Column headers are built from the config; two different configs that
would get the same header make the script fail (ambiguous), never merge. Each column's clocks are listed under it.
"""
import argparse
import json
import sys

DIAG = {"mlx-vlm-prefill-diag"}
# eryth-prompts-v1 ids_<L>.txt SHA-256 (tools/prompt_set/manifest.json)
CANON = {2048: "153ca78e76ac3d296beb2769dd70abc80a4f81051a8e67d6e2d786fa48171e87",
         16384: "d04e961c8bbd0e597ed1d2ef88bbb159335d09a0d60f527984570a9e2d4661dc",
         65536: "224e81a99b7375d6a1e63cd3cec823ca1f3613e03ed9c25092e79d4d17279be4",
         131072: "04dea7cde1224df58bc5b4d310ad2460004cd9ff7c3b88dfaddb585cac704b87",
         262144: "108ccbc621c965115e7d7bee366f09d416ac15864bb6d6a4628969b2219bb319",
         524288: "9054541a56aedb7068f4d2170971bbcc3222dfcc173ced193709c8803c83aea9",
         1048576: "859334bb4f4346f187acd120a691fdf266f47e997184e94e73bfde6f9db48cf7"}


def column(c):
    """The column identity: the config without what varies with the prompt length (ctx, length, digest); instead how
    ctx relates to the length and which prompt kind was used (the digest itself is checked against the manifest)."""
    d = {k: v for k, v in c.items() if k not in ("ctx", "prompt_length", "prompt")}
    d["ctx_minus_length"] = (c.get("ctx") or 0) - c["prompt_length"]
    p = str(c.get("prompt"))
    d["prompt_kind"] = "canonical ids" if p == CANON.get(c["prompt_length"]) else \
        "synthetic (llama-bench)" if p == "synthetic" else "mometal realistic" if p.startswith("mometal realistic") else None
    return d


def gen_ok(r):
    req, g, k = r["config"]["gen_requested"], r.get("gen"), r["kind"]
    if g is None:
        return False
    if k in ("eryth", "mlx-vlm", "mlx-vlm-spec", "mlx-vlm-nospec"):
        return g == req - 1
    return g == req  # race-client usage, llama-server predicted_n, llama-bench -n, CLI bench tokens after the first


def prompt_ok(r):
    c = r["config"]
    L = c["prompt_length"]
    if column(c)["prompt_kind"] is None:
        return False  # a digest that is not the manifest's for this length
    return (r.get("prompt_tokens") or r.get("prompt") or r.get("depth")) == L - 256


def header(c, fields):
    parts = [c["path"], f'{c["weights"]} kv {c["kv"]}', c["policy"]] + \
        (["prompt=" + str(c["prompt_kind"])] if c.get("prompt_kind") not in ("canonical ids", None) else [])
    if c.get("kind") in ("race-client", "mometal-cli-bench", "filliptm-cli-bench", "llama-server-ids", "llama-server-rc") \
            and "flags" not in fields:
        parts.append("flags=" + str(c.get("flags")))  # exact vs fast modes are defined by the flags: always shown
    parts += [f"{f}={c.get(f)}" for f in fields]
    return " · ".join(str(p).replace("|", "/") for p in parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--host", required=True)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--phase")
    ap.add_argument("--kinds")
    ap.add_argument("--ledger")
    ap.add_argument("--exactness", help="exact | speculative-exact-target | unverified | lossy: only configs of that class")
    ap.add_argument("--eryth", choices=("all", "0.2.2", "0.2.1"), default="all",
                    help="which eryth rows: the 0.2.2 phase (E022) only, the 0.2.1 rows only (history), or both")
    ap.add_argument("--title", default="", help="line printed above the table")
    a = ap.parse_args()
    tag = f"canon-0.2.1-{a.host}-2026-12-17"
    tag022 = f"canon-0.2.2-{a.host}-2026-12-17"
    phases = set(a.phase.split(",")) if a.phase else None
    kinds = set(a.kinds.split(",")) if a.kinds else None
    used, excl = [], []
    for line in open(a.results):
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if not (str(r.get("tag", "")).startswith(tag) or str(r.get("tag", "")).startswith(tag022)):
            continue
        if r.get("kind") == "eryth" and a.eryth != "all" and str(r.get("phase")).startswith("E022") != (a.eryth == "0.2.2"):
            continue
        if (phases and r.get("phase") not in phases) or (kinds and r.get("kind") not in kinds):
            continue
        if a.exactness and r.get("exactness") != a.exactness:
            continue
        why = None
        if r.get("kind") in DIAG:
            why = "diagnostic kind"
        elif "smoke" in str(r.get("tag")):
            why = "smoke row"
        elif r.get("invalid"):
            why = "invalid: " + r.get("invalid_reason", "")[:80]
        elif r.get("superseded"):
            why = "superseded: " + r["superseded"]
        elif not r.get("config_key"):
            why = "no config identity"
        elif r["config"]["gen_requested"] != a.gen:
            continue  # another table (streams / smoke)
        elif not prompt_ok(r):
            why = "prompt is not the manifest's L - 256 tokens"
        elif not gen_ok(r):
            why = f"generated {r.get('gen')} for {r['config']['gen_requested']} requested"
        elif r.get("decode_tps") is None or r.get("prefill_tps") is None:
            why = "no speed"
        (excl if why else used).append((r, why))
    for r, _ in used:
        r["_col"] = json.dumps(column(r["config"]), sort_keys=True)
    keys = {}
    for r, _ in used:
        keys.setdefault(r["_col"], column(r["config"]))
    extra = []
    for f in ("binary", "flags", "warmup", "ctx_minus_length", "prompt_kind", "kind", None):
        heads = {}
        for k, c in keys.items():
            heads.setdefault(header(c, extra), set()).add(k)
        if all(len(v) == 1 for v in heads.values()) or f is None:
            break
        extra.append(f)
    heads = {}
    for k, c in keys.items():
        heads.setdefault(header(c, extra), []).append(k)
    amb = {h: v for h, v in heads.items() if len(v) > 1}
    if amb:
        sys.exit("canon_table: ambiguous columns (same header, different configs): %s" % json.dumps(amb)[:2000])
    cols = sorted(keys, key=lambda k: (keys[k]["path"], str(keys[k]["weights"]), str(keys[k]["kv"]), keys[k]["policy"],
                                       header(keys[k], extra)))
    hdr = {k: header(keys[k], extra) for k in cols}
    groups = {}
    for r, _ in used:
        groups.setdefault((r["_col"], r["config"]["prompt_length"]), []).append(r)
    cell = {}
    for key, rs in groups.items():
        rs.sort(key=lambda r: r.get("ts") or "")
        if any(r.get("block_exclusive_lock") for r in rs):  # the redone block (COMP-X) replaces older attempts
            rs = [r for r in rs if r.get("block_exclusive_lock")]
        clean = [r for r in rs if not r.get("contended_effective")]
        cell[key] = (clean[-1] if clean else rs[-1], not clean, len(rs))
    lens = sorted({L for (_, L) in cell})
    # "fastest" columns: configs of one engine and drafter that differ only in a tuning flag (mlx-vlm MTP draft block
    # 2 vs 3). Per cell the higher clean decode (clean before flagged), prefill from that same attempt, setting shown.
    fgroups = {}
    for k in cols:
        if keys[k]["kind"] == "mlx-vlm-spec":
            g = json.dumps({x: v for x, v in keys[k].items() if x != "flags"}, sort_keys=True)
            fgroups.setdefault(g, []).append(k)
    fastest = [ks for ks in fgroups.values() if len(ks) > 1]
    fcell = {}
    for j, ks in enumerate(fastest):
        for L in lens:
            cand = [(cell[(k, L)], k) for k in ks if (k, L) in cell]
            if not cand:
                continue
            best = max(cand, key=lambda x: (not x[0][1], x[0][0]["decode_tps"]))
            # a flagged setting that measured faster is shown next to the clean pick, so the competitor's faster
            # setting is never hidden behind a slower clean one
            top = max(cand, key=lambda x: x[0][0]["decode_tps"])
            hi = (top[0][0]["decode_tps"], keys[top[1]]["flags"]) if top is not best and top[0][1] else None
            fcell[(j, L)] = (best[0], keys[best[1]]["flags"], hi)
    fnames = [f"F{j + 1}" for j in range(len(fastest))]
    SECTION = {"exact": "EXACT configurations: KV 16-bit or more, full lm_head, no approximate fast path, no speculation",
               "speculative-exact-target": "SPECULATIVE on an exact target, MEASURED lossless: every recorded stream "
                                           "of the mode is identical to its own plain greedy (stream_check.py)",
               "unverified": "SPECULATIVE on an exact target, UNVERIFIED: no stream of the mode was compared with "
                             "its own plain greedy, so losslessness is claimed, not measured",
               "lossy": "LOSSY configurations (KV8, approximate lm_head, w8a8 / FP16-copy ANE paths, or drafted modes "
                        "whose streams diverge from their own plain greedy): never compare with an exact column as "
                        "if equal"}
    out = [f"## {SECTION.get(a.exactness, 'all configurations')}\n"] if a.exactness else []
    if a.title:
        out.insert(0, f"# {a.title}\n")
    gpu_only = {}
    for metric, title in (("decode_tps", "decode tok/s"), ("prefill_tps", "prefill tok/s")):
        out.append(f"{title} ({a.host}, {a.gen}-token rows; columns by full config, legend below)\n")
        out.append("| prompt | " + " | ".join([f"c{i + 1}" for i in range(len(cols))] + fnames) + " |")
        out.append("|---|" + "---|" * (len(cols) + len(fnames)))
        for L in lens:
            vals = []
            for k in cols:
                c = cell.get((k, L))
                if not c:
                    vals.append("")
                    continue
                if metric == "prefill_tps" and str(c[0].get("prefill_clock") or "").startswith("GPU time"):
                    # never in a client/engine-wall column (asked 18:20): listed in the GPU-time line below
                    gpu_only.setdefault(k, []).append((L, c[0][metric]))
                    vals.append("GPU-time ‡")
                    continue
                v = c[0][metric]
                s = f"{v:,.1f}" if v < 1000 else f"{v:,.0f}"
                vals.append(s + (" †" if c[1] else "") + (f" ({c[2]})" if c[2] > 1 else ""))
            for j in range(len(fastest)):
                f = fcell.get((j, L))
                if not f:
                    vals.append("")
                    continue
                v = f[0][0][metric]
                hi = f[2] if metric == "decode_tps" else None
                vals.append((f"{v:,.1f}" if v < 1000 else f"{v:,.0f}") + (" †" if f[0][1] else "") + f" [{f[1]}]" +
                            (f" (flagged {f[2][1]}: {f[2][0]:,.1f} †)" if hi else ""))
            out.append(f"| {L:,} | " + " | ".join(vals) + " |")
        out.append("")
    colid0 = {k: f"c{i + 1}" for i, k in enumerate(cols)}
    for k, vs in gpu_only.items():
        out.append(f"‡ GPU-time prefill (not a wall clock; GPU busy time only, so it reads higher than a wall clock "
                   f"would): {colid0[k]}: " + ", ".join(f"{L:,} → {v:,.0f} tok/s" for L, v in vs) + "\n")
    out.append("† = no clean attempt (bench flag, process-id rescan, or started at thermal pressure above nominal); value from the last attempt. (n) = attempts "
               "in the cell; every attempt is in the ledger.\n")
    out.append("| col | config | exactness | prefill clock | decode clock |")
    out.append("|---|---|---|---|---|")
    for i, k in enumerate(cols):
        r0 = next(r for r, _ in used if r["_col"] == k)
        out.append(f"| c{i + 1} | {hdr[k]} | {r0.get('exactness')}: {r0.get('exactness_reason')} | "
                   f"{r0.get('prefill_clock')} | {r0.get('decode_clock')} |")
    colid = {k: f"c{i + 1}" for i, k in enumerate(cols)}
    for j, ks in enumerate(fastest):
        out.append(f"| F{j + 1} | fastest of {', '.join(colid[k] for k in ks)}: per cell the higher decode (clean "
                   f"attempts first), prefill from the same attempt; the setting used is in brackets | | | |")
    print("\n".join(out))
    if a.ledger:
        picked = {id(c[0]) for c in cell.values()}
        colid = {k: f"c{i + 1}" for i, k in enumerate(cols)}
        with open(a.ledger, "w") as f:
            f.write(f"# Attempt ledger, {a.host}, {a.gen}-token rows\n\nEvery attempt, used or not; state = run id.\n\n")
            f.write("| state (run id) | phase | col | L | prefill | decode | contended bench / rescan | thermal start / max (GPU max C) | used | excluded because |\n")
            f.write("|---|---|---|---|---|---|---|---|---|---|\n")
            for r, why in sorted(used + excl, key=lambda x: x[0].get("ts") or ""):
                f.write(f"| {r['state_dir'].split('/')[-1]} | {r.get('phase')} | {colid.get(r.get('_col'), '-')} | "
                        f"{(r.get('config') or {}).get('prompt_length')} | {r.get('prefill_tps')} | {r.get('decode_tps')} | "
                        f"{bool(r.get('contended'))} / {r.get('rescan_contended_material')} | "
                        f"{r.get('thermal_start_pressure')} / {r.get('thermal_max_pressure')} ({r.get('thermal_max_gpu_c')}) | "
                        f"{'yes' if id(r) in picked else ''} | {why or ''} |\n")


if __name__ == "__main__":
    main()
