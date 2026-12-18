#!/usr/bin/env python3
"""Publish the canonical-set benchmark (eryth-prompts-v1, 2026-12-17) into this repository: the rows behind every
published value (docs/bench/canon-2026-12-17.jsonl), the speed charts (docs/perf-<chip>.svg, drawn by
tools/perf_svg.py) and the generated parts of README.md and docs/benchmarks.md (between `<!-- canon:NAME -->` and
`<!-- /canon:NAME -->`). No number in those parts is typed by hand.

  tools/canon_publish.py                          # re-render charts and docs from the committed rows
  tools/canon_publish.py --import RECORD_DIR      # first re-import the rows from a benchmark record, then render

A record dir holds `tables/<host>-vs022-<class>-g128.md` with their attempt ledgers (`tables/ledger/`), the merged
rows (`--results`, default RECORD_DIR/../../engine/results.jsonl) and the machine state of every row
(`state/<host>/<run id>/state.jsonl`). The ledgers say which attempt each table cell uses; this script copies those
rows, with a fixed set of fields, and drops local paths and host names.

Series: eryth 0.2.2 by default (drafting with the drafter the release picks; measured token-identical to
--exact-plain) and with --exact-plain, next to each other engine's fastest configuration that is exact or measured
lossless (per cell: the clean attempt with the highest decode; prefill from that same attempt). Lossy
configurations (8-bit KV, approximate lm_head, drafted modes whose output differs from their own greedy) are listed
separately and never share a table or chart with the exact ones.
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROWS = os.path.join(ROOT, "docs/bench/canon-2026-12-17.jsonl")
CLASSES = ("exact", "speculative-exact-target", "lossy")
# Apple's rated memory bandwidth (GB/s) by chip and GPU cores; a spec-sheet figure, not a measurement
BANDWIDTH = {("Apple M4 Max", "40"): 546, ("Apple M4 Pro", "20"): 273, ("Apple M5 Max", "40"): 614}
COMPUTER = {"Mac16,6": "MacBook Pro", "Mac16,7": "MacBook Pro", "Mac17,14": "Mac Studio"}
HEADLINE = ["m4max", "m5max", "m4pro"]          # README chart: the first machine with eryth 0.2.2 rows
LENGTHS = [2048, 16384, 65536, 131072, 262144, 524288, 1048576]


def short_len(L):
    return f"{L // 1048576}M" if L >= 1048576 else f"{L // 1024}K"


# ---------------------------------------------------------------------------------------------------------- import
def scrub(s):
    """Local paths -> file name, and nothing that names a host or a user."""
    if s is None:
        return None
    s = str(s)
    s = re.sub(r"(?<![\w.])(?:~|/)(?:[^\s/\"']+/)+([^\s/\"']+)", r"\1", s)
    return s


def engine_of(r):
    k, path = r["kind"], (r.get("config") or {}).get("path") or ""
    if k == "eryth":
        return "eryth"
    if k.startswith("mlx-vlm"):
        return "mlx-vlm"
    if k.startswith("llama"):
        return "llama.cpp"
    for e in ("mometal", "filliptm"):
        if path.startswith(e):
            return e
    return None


def series_of(r):
    """The published series a row belongs to, or None (not published: other clocks, other prompts, diagnostics)."""
    c, k, e = r["config"], r["kind"], engine_of(r)
    cli = "CLI" in c["path"]
    if c.get("prompt_kind") == "synthetic" or k == "llama-bench":
        return f"llama-bench {c['weights']}" if k == "llama-bench" else None
    if k in ("llama-server-ids", "mometal-bench", "mlx-vlm-prefill-diag"):
        return None   # server-reported clock (superseded by client-clock reruns) / not the canonical prompt / diagnostic
    if k == "eryth":
        if c["kv"] != 16:
            return None
        mode = "--exact-plain" if c["policy"] == "plain" else "default"
        return f"eryth {mode} {c['weights']}"
    if e == "mlx-vlm" and c.get("warmup") not in (None, 1024):
        return None   # warm-up variants of a diagnostic; the method's warm-up is 1,024 tokens
    if e == "llama.cpp":
        return f"llama-server {c['weights']}"
    return f"{e} CLI" if cli else e


def machine_of(state_file):
    h = json.loads(open(state_file).readline())
    slug = h["chip"].replace("Apple ", "").replace(" ", "").lower()
    bw = BANDWIDTH.get((h["chip"], str(h["gpu_cores"])))
    cores = h["cpu_cores"].replace(" + ", ", ").lower()
    name = (f"{COMPUTER.get(h['model_id'], 'Mac')} ({h['model_id']}), {h['chip']} "
            f"({sum(int(x) for x in re.findall(r'\d+', h['cpu_cores']))}-core CPU: {cores}; {h['gpu_cores']}-core GPU), "
            f"{h['mem_gb']:.0f} GB, {bw} GB/s rated, macOS {h['macos']}, iogpu.wired_limit_mb {h['gpu_wired_limit_mb']}")
    return slug, h["chip"].replace("Apple ", ""), name


def parse_ledger(path):
    out = []
    for line in open(path):
        f = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(f) != 10 or not re.match(r"\d{8}-\d{6}-", f[0]):
            continue
        out.append({"run_id": f[0], "col": f[2], "L": f[3], "used": f[8] == "yes", "excluded": f[9]})
    return out


def do_import(rec, results):
    tabs = os.path.join(rec, "tables")
    hosts = sorted({m.group(1) for f in os.listdir(tabs) if (m := re.match(r"(.+)-vs022-exact-g128\.md$", f))})
    want = {}   # (host, run_id) -> (class, attempts)
    for h in hosts:
        for cls in CLASSES:
            p = os.path.join(tabs, "ledger", f"{h}-vs022-{cls}-g128.md")
            if not os.path.exists(p):
                continue
            led = parse_ledger(p)
            for x in led:
                if x["used"]:
                    n = sum(1 for y in led if y["col"] == x["col"] and y["L"] == x["L"] and not y["excluded"])
                    want[(h, x["run_id"])] = (cls, n)
    rows = {}
    for line in open(results):
        if '"canon-0.2' not in line:
            continue
        r = json.loads(line)
        rid = str(r.get("state_dir", "")).rstrip("/").split("/")[-1]
        h = (r.get("config") or {}).get("host")
        if (h, rid) in want and not r.get("superseded") and not r.get("invalid"):
            rows[(h, rid)] = r                   # the last merged copy wins, as in the record's tables
    missing = [k for k in want if k not in rows]
    if missing:
        sys.exit(f"canon_publish: {len(missing)} ledger cells have no merged row, e.g. {missing[:3]}")
    out, machines = [], {}
    for (h, rid), r in sorted(rows.items(), key=lambda kv: (kv[0][0], kv[1].get("ts") or "")):
        cls, n = want[(h, rid)]
        if r.get("exactness") != cls:
            sys.exit(f"canon_publish: {rid}: row class {r.get('exactness')} but table class {cls}")
        s = series_of(r)
        if s is None:
            continue
        if h not in machines:
            machines[h] = machine_of(os.path.join(rec, "state", h, rid, "state.jsonl"))
        slug, chip, name = machines[h]
        c = r["config"]
        out.append({
            "run_id": rid, "ts": r.get("ts"), "machine": slug, "chip": chip, "machine_name": name,
            "series": s, "engine": engine_of(r), "class": cls, "class_reason": scrub(r.get("exactness_reason")),
            "kind": r["kind"], "path": scrub(c["path"]), "binary": scrub(c.get("binary")),
            "eryth_version": r.get("eryth_version"), "eryth_commit": r.get("eryth_commit"),
            "draft_choice": r.get("draft_choice"), "weights": c["weights"], "kv": c["kv"], "policy": c["policy"],
            "flags": scrub(c.get("flags") if isinstance(c.get("flags"), str) else json.dumps(c.get("flags"), sort_keys=True)),
            "warmup": c.get("warmup"), "ctx": c.get("ctx"),
            "prompt_set": r.get("prompt_set") or "eryth-prompts-v1", "prompt_length": c["prompt_length"],
            "prompt_tokens": r.get("prompt_tokens") or r.get("prompt") or r.get("depth"),
            "prompt_sha256": r.get("prompt_sha256") or c.get("prompt"),
            "gen": r.get("gen"), "gen_definition": r.get("gen_definition"),
            "prefill_tps": r["prefill_tps"], "decode_tps": r["decode_tps"],
            "prefill_clock": scrub(r.get("prefill_clock")), "decode_clock": scrub(r.get("decode_clock")),
            "clean": not r.get("contended_effective"), "attempts": n,
            "thermal_start": r.get("thermal_start_pressure"), "thermal_max": r.get("thermal_max_pressure"),
            "peak_rss_gb": r.get("peak_rss_gb"),
        })
    os.makedirs(os.path.dirname(ROWS), exist_ok=True)
    with open(ROWS, "w") as f:
        for o in out:
            f.write(json.dumps(o, sort_keys=False) + "\n")
    print(f"canon_publish: {len(out)} rows from {len(machines)} machines -> {os.path.relpath(ROWS, ROOT)}")


# ---------------------------------------------------------------------------------------------------------- model
def load():
    return [json.loads(l) for l in open(ROWS)] if os.path.exists(ROWS) else []


def pick(rows):
    """One cell: clean attempts first, then the highest decode; prefill from the same attempt."""
    return max(rows, key=lambda r: (r["clean"], r["decode_tps"])) if rows else None


def cells(rows, slug, series, lossless=True):
    """{length: row} for a series on a machine, from the exact + measured-lossless classes (or the lossy class)."""
    by = {}
    for r in rows:
        if r["machine"] == slug and r["series"] == series and ((r["class"] != "lossy") == lossless):
            by.setdefault(r["prompt_length"], []).append(r)
    return {L: pick(v) for L, v in by.items()}


def fmt(r, key):
    if r is None:
        return ""
    v = r[key]
    s = f"{v:,.1f}" if v < 1000 else f"{v:,.0f}"
    if key == "prefill_tps" and str(r["prefill_clock"]).lower().startswith("gpu"):
        s = f"({s} GPU time)"
    return s + ("" if r["clean"] else " †")


def machines(rows):
    seen = {}
    for r in rows:
        seen.setdefault(r["machine"], (r["chip"], r["machine_name"]))
    return seen


def has_eryth022(rows, slug):
    """The machine has eryth 0.2.2 default rows at 4 bits (measured lossless), so it gets a chart."""
    return any(r["machine"] == slug and r["series"] == "eryth default W4" and r["class"] != "lossy"
               and str(r.get("eryth_version", "")).startswith("0.2.2") for r in rows)


# Lossless (exact or measured-lossless) columns of the 4-bit tables, in order; chart series are the first five
COLS4 = [("eryth speculative exact", "eryth default W4"), ("eryth --exact-plain", "eryth --exact-plain W4"), ("mometal", "mometal"),
         ("filliptm", "filliptm"), ("llama.cpp Q4_0", "llama-server Q4_0"), ("mlx-vlm", "mlx-vlm"),
         ("llama.cpp UD-Q4_K_M", "llama-server UD-Q4_K_M"), ("llama-bench Q4_0 ‡", "llama-bench Q4_0")]
CHART = [("eryth speculative exact", "eryth default W4", "s0"), ("eryth --exact-plain", "eryth --exact-plain W4", "s5"),
         ("mometal", "mometal", "s4"), ("filliptm", "filliptm", "s3"), ("llama.cpp", "llama-server Q4_0", "s2")]


def chart_spec(rows, slug, chip, name):
    lens = []
    for L in LENGTHS:
        comp = sum(1 for _, s, _ in CHART[2:] if cells(rows, slug, s).get(L))
        if cells(rows, slug, CHART[0][1]).get(L) and comp >= 2:
            lens.append(L)
    lens = lens[:4]
    data = {}
    for metric, key in (("Decode", "decode_tps"), ("Prefill", "prefill_tps")):
        data[metric] = {lab: [(cells(rows, slug, s).get(L) or {}).get(key) for L in lens] for lab, s, _ in CHART}
    title = name.split(", macOS")[0]
    title = re.sub(r" \(Mac[\d,]+\)", "", title)
    title = re.sub(r"\(\d+-core CPU: [^;]+; ", "(", title)
    title = re.sub(r", \d+ GB/s rated", "", title)
    return {"title": f"Qwen4-35B-A3B · {title}, 4-bit weights",
            "series": [(lab, col) for lab, _, col in CHART],
            "prompts": [short_len(L) for L in lens],
            "note": "greedy, 128 tokens, eryth-prompts-v1; every engine exact or measured lossless; "
                    "n/m = not measured", "data": data}


# ---------------------------------------------------------------------------------------------------------- render
def table(rows, slug, cols, key, lossless=True):
    cs = {lab: cells(rows, slug, s, lossless) for lab, s in cols}
    cols = [(lab, s) for lab, s in cols if cs[lab]]
    lens = [L for L in LENGTHS if any(cs[lab].get(L) for lab, _ in cols)]
    out = ["| prompt | " + " | ".join(lab for lab, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    for L in lens:
        out.append(f"| {short_len(L)} | " + " | ".join(fmt(cs[lab].get(L), key) for lab, _ in cols) + " |")
    return "\n".join(out)


def gain(rows, slug, w):
    d, p = cells(rows, slug, f"eryth default {w}"), cells(rows, slug, f"eryth --exact-plain {w}")
    g = [d[L]["decode_tps"] / p[L]["decode_tps"] - 1 for L in d if L in p]
    return (min(g), max(g), len(g)) if g else None


def pgain(rows, slug, w):
    d, p = cells(rows, slug, f"eryth default {w}"), cells(rows, slug, f"eryth --exact-plain {w}")
    g = [d[L]["prefill_tps"] / p[L]["prefill_tps"] - 1 for L in d if L in p]
    return (min(g), max(g), len(g)) if g else None


def pct(g):
    lo, hi = round(g[0] * 100), round(g[1] * 100)
    return f"{lo}%" if lo == hi else f"{lo}-{hi}%"


def short_mode(r):
    kv = {8: "KV8", 16: "KV16", "engine default": "KV8 (default)"}.get(r["kv"], f"KV {r['kv']}")
    pol = {"plain": "no drafting", "dflash+pld": "DFlash + PLD", "dflash": "DFlash", "mtp": "MTP",
           "draft-mtp": "MTP", "draft-dflash2": "DFlash 2"}.get(r["policy"], r["policy"])
    why = r["class_reason"] or ""
    m = re.search(r"diverges at token (\d+) \(of (\d+)\) from \S+ at (\d+)", why)
    if m:
        why = f"output differs from its own greedy at token {m.group(1)} of {m.group(2)} at {short_len(int(m.group(3)))}"
    elif "needs" in why:
        f, m4 = r["flags"] or "", r["chip"].startswith("M4")
        why = "lossy defaults on: " + ", ".join(x for x in (
            "8-bit KV" if r["kv"] != 16 else None,
            "approximate lm_head (FastLmHead)" if r["engine"] == "mometal" and "--invariant" not in f else None,
            "ANE prefill" if r["engine"] == "mometal" and "--ane-models off" not in f and r["chip"] == "M4 Max" else None,
            "ANE FP16-copy projections" if r["engine"] == "filliptm" and "--ane-models off" not in f and m4 else None)
            if x)
    via = ("CLI" if "CLI" in r["path"] else "server" if "server" in r["path"] or "HTTP" in r["path"] else
           "Python" if r["engine"] == "mlx-vlm" else "")
    flags = r["flags"] if r["engine"] in ("mometal", "filliptm") else None
    return f"{r['engine']} {via}, {kv}, {pol}" + (f" (`{flags}`)" if flags else "") + f": {why}"


def lossy_block(rows, slug):
    """Fastest lossy decode per engine and length, with the mode named; prefill from the same attempt."""
    engines = ["mometal", "filliptm", "llama.cpp", "mlx-vlm"]
    best, modes = {}, []
    for e in engines:
        for L in LENGTHS:
            rs = [r for r in rows if r["machine"] == slug and r["engine"] == e and r["class"] == "lossy"
                  and r["prompt_length"] == L]
            r = pick(rs)
            if r:
                m = short_mode(r)
                if m not in modes:
                    modes.append(m)
                best[(e, L)] = (r, modes.index(m) + 1)
    if not best:
        return "No lossy configuration was measured on this machine."
    es = [e for e in engines if any(k[0] == e for k in best)]
    lens = [L for L in LENGTHS if any(k[1] == L for k in best)]
    out = ["| prompt | " + " | ".join(f"{e} decode | {e} prefill" for e in es) + " |",
           "|---|" + "---|---|" * len(es)]
    for L in lens:
        vals = []
        for e in es:
            b = best.get((e, L))
            vals += [f"{fmt(b[0], 'decode_tps')} [{b[1]}]", fmt(b[0], "prefill_tps")] if b else ["", ""]
        out.append(f"| {short_len(L)} | " + " | ".join(vals) + " |")
    out.append("")
    out += [f"{i + 1}. {m}" for i, m in enumerate(modes)]
    return "\n".join(out)


def rows_block(rows, slug):
    used = {}
    for lab, s in COLS4 + [("eryth speculative exact W8", "eryth default W8"), ("eryth --exact-plain W8", "eryth --exact-plain W8")]:
        for L, r in cells(rows, slug, s).items():
            used[r["run_id"]] = (lab, r)
    for e in ("mometal", "filliptm", "llama.cpp", "mlx-vlm"):     # the lossy table's cells
        for L in LENGTHS:
            r = pick([r for r in rows if r["machine"] == slug and r["engine"] == e and r["class"] == "lossy"
                      and r["prompt_length"] == L])
            if r:
                used[r["run_id"]] = (f"{e} (lossy)", r)
    out = ["| column | prompt | run id | config | prefill clock / decode clock | attempts |", "|---|---|---|---|---|---|"]
    for rid, (lab, r) in sorted(used.items(), key=lambda x: (x[1][0], x[1][1]["prompt_length"])):
        cfg = f"{r['path']}, {r['weights']}, KV {r['kv']}, {r['policy']}" + (f", `{r['flags']}`" if r["flags"] and r["engine"] != "eryth" and r["flags"] != "null" else "")
        out.append(f"| {lab} | {short_len(r['prompt_length'])} | `{rid}` | {cfg} | {r['prefill_clock']} / "
                   f"{r['decode_clock']} | {r['attempts']} |")
    return "\n".join(out)


def machine_section(rows, slug, chip, name):
    g4, g8 = gain(rows, slug, "W4"), gain(rows, slug, "W8")
    s = [f"### {chip}, 4-bit weights", "", f"{name}.", ""]
    if not has_eryth022(rows, slug):
        s += ["eryth 0.2.2 rows for this machine are still being measured and will be added here.", ""]
    else:
        s += [f"![Decode and prefill tok/s on the {chip}](perf-{slug}.svg)", ""]
    s += ["Exact or measured-lossless configurations, decode tok/s:", "", table(rows, slug, COLS4, "decode_tps"), "",
          "Prefill tok/s, same cells (prefill and decode of a cell come from the same attempt):", "",
          table(rows, slug, COLS4, "prefill_tps"), ""]
    if g4:
        p4 = pgain(rows, slug, "W4")
        s += [f"At 4 bits eryth's default decodes {pct(g4)} faster than `--exact-plain` here ({g4[2]} lengths), with "
              f"identical output; its prefill differs by {p4[0]:+.1%} to {p4[1]:+.1%}.", ""]
    w8 = [("eryth default", "eryth default W8"), ("eryth --exact-plain", "eryth --exact-plain W8")]
    if any(cells(rows, slug, x) for _, x in w8):
        s += ["8-bit weights (eryth only; no other engine was run at 8 bits), decode tok/s:", "",
              table(rows, slug, w8, "decode_tps"), "", "Prefill tok/s:", "", table(rows, slug, w8, "prefill_tps"), ""]
        if g8:
            p8 = pgain(rows, slug, "W8")
            s += [f"At 8 bits the default decodes {pct(g8)} faster than `--exact-plain` ({g8[2]} lengths); prefill "
                  f"differs by {p8[0]:+.1%} to {p8[1]:+.1%}.", ""]
    s += ["Lossy configurations (never equal to an exact number: 8-bit KV, approximate lm_head or ANE paths, or "
          "drafting whose output differs from the engine's own greedy decoding). Per engine and length the fastest "
          "lossy configuration measured, decode tok/s with the configuration in brackets:", "",
          lossy_block(rows, slug), "",
          "<details><summary>Rows behind each value</summary>", "", rows_block(rows, slug), "", "</details>", ""]
    return "\n".join(s)


def readme_perf(rows):
    ms = machines(rows)
    head = next((m for m in HEADLINE if m in ms and has_eryth022(rows, m)), None)
    if head is None:
        return "Results on the canonical prompt set are being measured."
    chip, name = ms[head]
    cols = [("eryth speculative exact", "eryth default W4"), ("eryth --exact-plain", "eryth --exact-plain W4"), ("mometal", "mometal"),
            ("filliptm", "filliptm"), ("llama.cpp", "llama-server Q4_0"), ("mlx-vlm", "mlx-vlm")]
    g = gain(rows, head, "W4")
    lossy = [r for r in rows if r["machine"] == head and r["class"] == "lossy"]
    fastest = max(lossy, key=lambda r: r["decode_tps"]) if lossy else None
    out = [f"![Decode and prefill tok/s on the {chip}, eryth vs mometal, filliptm and llama.cpp](docs/perf-{head}.svg)",
           "",
           f"Decode tok/s, Qwen4-35B-A3B 4-bit, greedy, 128 tokens, canonical prompts `eryth-prompts-v1` (the same "
           f"token ids for every engine). {name}, 2026-12-17:", "",
           table(rows, head, cols, "decode_tps"), "",
           "Every engine here is in an exact configuration (16-bit KV, full lm_head, no approximate path) or a "
           "drafted one whose output was measured identical to its own greedy decoding; per engine and length the "
           "fastest such configuration measured. eryth's default drafts (MTP at 4 bits, DFlash at 8 bits) and its "
           "output equals `--exact-plain`" + (f"; it decodes {pct(g)} faster than "
                                              f"`--exact-plain` here" if g else "") + ". "
           "llama.cpp: llama-server on the Q4_0 GGUF (the GGUF closest in size to MLX 4-bit). Clocks: eryth is timed "
           "in the engine, mometal, filliptm and llama.cpp on the client over their HTTP stream, mlx-vlm in Python. "
           "† marks a cell with no uncontended attempt."]
    if fastest:
        out += ["", f"Lossy modes of the other engines (8-bit KV, approximate lm_head, drafting whose output "
                    f"differs from their own greedy) decode faster, up to {fastest['decode_tps']:,.1f} tok/s here "
                    f"({short_mode(fastest).split(' (`')[0].split(':')[0]}, {short_len(fastest['prompt_length'])}: "
                    f"{short_mode(fastest).split(': ', 1)[1]}). They are listed separately in the benchmarks and are "
                    f"not comparable with exact numbers."]
    others = [m for m in HEADLINE if m in ms and m != head]
    out += ["", "Other machines (" + ", ".join(ms[m][0] for m in others) + "), every row, clock and the method: "
            "[docs/benchmarks.md](docs/benchmarks.md)." if others else
            "Every row, clock and the method: [docs/benchmarks.md](docs/benchmarks.md)."]
    return "\n".join(out)


def readme_install(rows):
    gs = [g for m in machines(rows) for w in ("W4", "W8") if (g := gain(rows, m, w))]
    if not gs:
        return "eryth drafters --model <snapshot dir>              # drafter weights: faster decoding, identical output"
    rng = pct((min(g[0] for g in gs), max(g[1] for g in gs)))
    return f"eryth drafters --model <snapshot dir>              # drafter weights: {rng} faster decoding, identical output"


def results_section(rows):
    ms = machines(rows)
    out = ["All values are tok/s, 2026-12-17 (UTC-5), Qwen4-35B-A3B, greedy, 128 tokens, canonical prompts "
           "`eryth-prompts-v1`. eryth is 0.2.2 (" + ", ".join(sorted({(r['eryth_commit'] or '')[:7] for r in rows
                                                                       if r['engine'] == 'eryth'} - {''})) + "). "
           "Every value is one row of [`bench/canon-2026-12-17.jsonl`](bench/canon-2026-12-17.jsonl) "
           "(run id, config, clocks, attempts); `tools/canon_publish.py` makes the tables and charts from it.", "",
           "How to read the tables:", "",
           "- **Classes.** Exact: 16-bit KV (bf16 for mlx-vlm, f16 for llama.cpp), full lm_head, no approximate path, "
           "no drafting. Measured lossless: an exact target plus a drafter, where every recorded stream of the "
           "configuration (every length it ran, 128 tokens, and 256 tokens where run) is token-identical to the same engine's plain greedy stream. "
           "Lossy: everything else, including drafted modes whose stream differs from their own greedy stream "
           "anywhere. Classes follow measurement, not the vendor's claim.",
           "- **Columns.** eryth: the 0.2.2 default (drafts with the drafter it picks: MTP chain 2 at 4 bits, DFlash "
           "at 8 bits) and `--exact-plain`. Every other engine: per length the fastest of its exact and "
           "measured-lossless configurations (clean attempts first; the configuration of each cell is in the rows "
           "list). mometal d757431 and filliptm 76923b3 run through their HTTP servers with their exact flags; "
           "llama.cpp is llama-server on the canonical ids; mlx-vlm 0.8.5 is `generate_step` (and its MTP drafter "
           "where that measured lossless).",
           "- **Clocks.** eryth: engine wall clock (prefill ends with the first token; decode is (N-1)/t after it). "
           "mometal, filliptm and llama-server: client wall clock over the HTTP stream (prefill = prompt / time to "
           "the first streamed token, so it includes HTTP; decode between the first and last streamed token). "
           "mlx-vlm: Python wall clock around the generator. llama-bench (‡): its own internal rate on synthetic "
           "tokens, separate runs. filliptm's bench CLI prints GPU time for prefill, so those values are marked "
           "\"GPU time\" and are not wall clock.",
           "- **Marks.** † = no attempt of the cell passed the contention check (foreign process by pid, foreign GPU "
           "or disk work, or a start above nominal thermal pressure); the value is from the last attempt. Empty = "
           "not measured (the competitors ran 2K-64K; their 128K and longer rows exist only where listed).",
           "- **Weights.** eryth, mometal, filliptm and mlx-vlm read the same MLX 4-bit files. llama.cpp reads GGUF: "
           "Q4_0 (32.17 GB, 4.56 bits/weight, the closest in size) and unsloth UD-Q4_K_M (35.18 GB, 4.99).", ""]
    for slug in HEADLINE + sorted(set(ms) - set(HEADLINE)):
        if slug in ms:
            out.append(machine_section(rows, slug, *ms[slug]))
    return "\n".join(out)


def replace_block(path, name, text):
    s = open(path).read()
    a, b = f"<!-- canon:{name} -->", f"<!-- /canon:{name} -->"
    if a not in s:
        sys.exit(f"canon_publish: {path} has no {a}")
    i, j = s.index(a) + len(a), s.index(b)
    s = s[:i] + "\n" + text.rstrip() + "\n" + s[j:]
    open(path, "w").write(s)


def render():
    rows = load()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import perf_svg
    for slug, (chip, name) in machines(rows).items():
        if has_eryth022(rows, slug):
            out = os.path.join(ROOT, f"docs/perf-{slug}.svg")
            perf_svg.draw(out, chart_spec(rows, slug, chip, name))
            print("wrote", os.path.relpath(out, ROOT))
    readme = os.path.join(ROOT, "README.md")
    replace_block(readme, "perf", readme_perf(rows))
    replace_block(readme, "install", "```\nbrew install druse-ai/tap/eryth     # or: uv tool install eryth / pip install eryth\n"
                  + readme_install(rows) + "\neryth server --model <snapshot dir> --port 8105    # OpenAI-compatible server (docs/server.md)\n```")
    replace_block(os.path.join(ROOT, "docs/benchmarks.md"), "results", results_section(rows))
    print("updated README.md, docs/benchmarks.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--import", dest="rec", help="benchmark record dir to import the rows from")
    ap.add_argument("--results", help="merged rows (default RECORD/../../engine/results.jsonl)")
    a = ap.parse_args()
    if a.rec:
        do_import(a.rec, a.results or os.path.join(a.rec, "../../engine/results.jsonl"))
    render()


if __name__ == "__main__":
    main()
