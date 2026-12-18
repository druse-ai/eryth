#!/usr/bin/env python3
"""Publish the canonical-set benchmark (eryth-prompts-v1, 2026-12-17) into this repository: the rows behind every
published value (docs/bench/canon-2026-12-17.jsonl), the speed charts (docs/perf-<chip>.svg, drawn by
tools/perf_svg.py) and the generated parts of README.md and docs/benchmarks.md (between `<!-- canon:NAME -->` and
`<!-- /canon:NAME -->`). No measured value in those parts is typed by hand; the README notes also cite two
facts from docs/design.md (QW_SPIN) and docs/correctness.md (tensor-op prefill).

  tools/canon_publish.py                          # re-render charts and docs from the committed rows
  tools/canon_publish.py --import RECORD_DIR      # first re-import the rows from a benchmark record, then render

A record dir holds `tables/<host>-vs022-<class>-g128.md` with their attempt ledgers (`tables/ledger/`), the merged
rows (`--results`, default RECORD_DIR/../../engine/results.jsonl) and the machine state of every row
(`state/<host>/<run id>/state.jsonl`). The ledgers say which attempt each table cell uses; this script copies those
rows, with a fixed set of fields, and drops local paths and host names.

Two comparisons, never mixed in one table or chart panel:
- Plain decode (no drafting): eryth --exact-plain next to each other engine's exact plain configurations (16-bit KV,
  full lm_head, no approximate path).
- Fastest decode with drafting: eryth 0.2.2 by default (drafting with the drafter the release picks; measured
  token-identical to --exact-plain) next to each other engine's fastest drafted configuration per length, lossy or
  not, with how its greedy stream compares to the same engine's plain greedy stream (from the row's class_reason).
Each row in the JSONL is the ledger's used attempt of one configuration at one length (its last clean attempt, or
the last attempt marked † if none is clean).
Where several configurations fill one cell, the cell takes the clean one with the highest decode; prefill comes from
that same row. docs/benchmarks.md also gets eryth's 8-bit rows and each engine's fastest lossy decode without
drafting (8-bit KV, approximate lm_head, ANE paths). The docs link the JSONL for run ids and configurations instead
of listing them.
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


def plain_cells(rows, slug, series):
    """{length: row} for a series on a machine, exact class with no drafting only."""
    by = {}
    for r in rows:
        if r["machine"] == slug and r["series"] == series and r["class"] == "exact" and r["policy"] == "plain":
            by.setdefault(r["prompt_length"], []).append(r)
    return {L: pick(v) for L, v in by.items()}


# Plain decode (no drafting) rows of the 4-bit tables, in order. The README shows the first five.
PLAIN = [("eryth --exact-plain", "eryth --exact-plain W4"), ("mometal", "mometal"), ("filliptm", "filliptm"),
         ("llama.cpp Q4_0", "llama-server Q4_0"), ("mlx-vlm", "mlx-vlm"),
         ("llama.cpp UD-Q4_K_M", "llama-server UD-Q4_K_M"), ("llama-bench Q4_0 ‡", "llama-bench Q4_0")]
DRAFT_ENGINES = ["eryth", "mometal", "filliptm", "llama.cpp", "mlx-vlm"]
POLICY = {"plain": "no drafting", "dflash+pld": "DFlash + PLD", "dflash": "DFlash", "mtp": "MTP",
          "draft-mtp": "MTP", "draft-dflash2": "DFlash 2", "rule:mtp1": "MTP", "rule:mtp2": "MTP",
          "rule:dflash": "DFlash"}
# Chart: one colour per engine; eryth's two modes keep their own colours. Hatched bars: output differs from the
# engine's own plain greedy.
CHART_PLAIN = [("eryth --exact-plain", "eryth --exact-plain W4", "s5"), ("mometal", "mometal", "s4"),
               ("filliptm", "filliptm", "s3"), ("llama.cpp", "llama-server Q4_0", "s2")]
CHART_DRAFT = [("eryth speculative exact", "eryth", "s0"), ("mometal", "mometal", "s4"),
               ("filliptm", "filliptm", "s3"), ("llama.cpp", "llama.cpp", "s2")]


def lossy_settings(r):
    """The settings that make a configuration lossy before any drafting (empty for 16-bit KV and full lm_head)."""
    f, m4 = r["flags"] or "", r["chip"].startswith("M4")
    return [x for x in (
        "8-bit KV" if r["kv"] not in (16, "f16", "bf16") else None,
        "approximate lm_head (FastLmHead)" if r["engine"] == "mometal" and "--invariant" not in f else None,
        "ANE prefill" if r["engine"] == "mometal" and "--ane-models off" not in f and r["chip"] == "M4 Max" else None,
        "ANE FP16-copy projections" if r["engine"] == "filliptm" and "--ane-models off" not in f and m4 else None)
        if x]


def via(r):
    return ("CLI" if "CLI" in r["path"] else "server" if "server" in r["path"] or "HTTP" in r["path"] else
            "Python" if r["engine"] == "mlx-vlm" else "")


def draft_label(r):
    """Engine and drafting mode, plus any lossy setting, e.g. 'mometal, DFlash + PLD; 8-bit KV, ...'."""
    pol = POLICY.get(r["policy"], r["policy"])
    if r["engine"] == "eryth":
        return f"eryth speculative exact ({pol})"
    name = r["engine"] + (" CLI" if via(r) == "CLI" else "") + (f" {r['weights']}" if r["engine"] == "llama.cpp" else "")
    ls = [x.replace(" (FastLmHead)", "") for x in lossy_settings(r)]
    return f"{name}, {pol}" + (f"; {', '.join(ls)}" if ls else "")


def greedy_match(r):
    """How the configuration's greedy stream compares to the same engine's plain greedy stream, from class_reason."""
    why = r["class_reason"] or ""
    m = re.search(r"streams identical to .*? at (.*) \((\d+) checks\)", why)
    if m:
        return f"identical ({m.group(2)} of {m.group(2)} streams)"
    m = re.search(r"diverges at token (\d+) \(of (\d+)\) from \S+ at (\d+) \(gen \d+\); (\d+ of \d+) streams differ", why)
    if m:
        return f"differs ({m.group(4)} streams), first at token {m.group(1)} ({short_len(int(m.group(3)))})"
    return "not compared"


def drafted(rows, slug, lossy_plain=False):
    """Fastest drafted decode per engine and length, lossy or not (lossy_plain: fastest lossy decode with no
    drafting). Returns (table rows, winners): each table row is (label, match, {length: row}) for a configuration
    that is its engine's fastest at one length or more; configurations with the same label and match (mlx-vlm draft
    block 2 and 3, flag variants) share a row, per length the clean one with the highest decode.
    winners: {(engine, length): row}."""
    groups, order = {}, []
    for r in rows:
        if r["machine"] != slug or r["series"].startswith("llama-bench"):
            continue
        if lossy_plain != (r["policy"] == "plain") or (lossy_plain and r["class"] != "lossy"):
            continue
        if r["engine"] == "eryth" and r["series"] != "eryth default W4":
            continue
        k = (r["engine"], draft_label(r), greedy_match(r))
        if k not in groups:
            groups[k] = {}
            order.append(k)
        groups[k].setdefault(r["prompt_length"], []).append(r)
    groups = {k: {L: pick(v) for L, v in g.items()} for k, g in groups.items()}
    winners, won = {}, {}
    for e in DRAFT_ENGINES:
        for L in LENGTHS:
            cand = [(g[L], k) for k, g in groups.items() if k[0] == e and L in g]
            if cand:
                r, k = max(cand, key=lambda x: (x[0]["clean"], x[0]["decode_tps"]))
                winners[(e, L)] = r
                won.setdefault(k, L)
    keep = sorted(won, key=lambda k: (DRAFT_ENGINES.index(k[0]), won[k], order.index(k)))
    out = []
    for k in keep:
        lab = k[1]
        if sum(1 for j in keep if j[1] == lab) > 1:          # same label, different streams: name the flags
            fl = sorted({r["flags"] for r in groups[k].values()})
            lab += " (" + ", ".join(f"`{f}`" for f in fl) + ")"
        out.append((lab, k[2], groups[k]))
    return out, winners


def chart_spec(rows, slug, chip, name):
    plain = {lab: plain_cells(rows, slug, s) for lab, s, _ in CHART_PLAIN}
    _, win = drafted(rows, slug)
    lens = []
    for L in LENGTHS:
        comp = sum(1 for lab, _, _ in CHART_PLAIN[1:] if plain[lab].get(L))
        if plain[CHART_PLAIN[0][0]].get(L) and win.get(("eryth", L)) and comp >= 2:
            lens.append(L)
    lens = lens[:4]
    dec_plain = {lab: [(plain[lab].get(L) or {}).get("decode_tps") for L in lens] for lab, _, _ in CHART_PLAIN}
    dec_draft = {lab: [(win.get((e, L)) or {}).get("decode_tps") for L in lens] for lab, e, _ in CHART_DRAFT}
    hatch = {lab: [bool(win.get((e, L))) and win[(e, L)]["class"] == "lossy" for L in lens] for lab, e, _ in CHART_DRAFT}
    pre = {lab: [(plain[lab].get(L) or {}).get("prefill_tps") for L in lens] for lab, _, _ in CHART_PLAIN}
    vmax = max(v for d in (dec_plain, dec_draft) for s in d.values() for v in s if v is not None)
    title = name.split(", macOS")[0]
    title = re.sub(r" \(Mac[\d,]+\)", "", title)
    title = re.sub(r"\(\d+-core CPU: [^;]+; ", "(", title)
    title = re.sub(r", \d+ GB/s rated", "", title)
    return {"title": f"Qwen4-35B-A3B · {title}, 4-bit weights",
            "legend": [(lab, col) for lab, _, col in CHART_DRAFT[:1] + CHART_PLAIN],
            "hatch_label": "lossy mode",
            "prompts": [short_len(L) for L in lens],
            "panels": [
                {"name": "Plain decode", "series": [(lab, col) for lab, _, col in CHART_PLAIN], "data": dec_plain,
                 "vmax": vmax},
                {"name": "Fastest drafted decode", "series": [(lab, col) for lab, _, col in CHART_DRAFT],
                 "data": dec_draft, "hatch": hatch, "vmax": vmax},
                {"name": "Prefill (plain runs)", "series": [(lab, col) for lab, _, col in CHART_PLAIN], "data": pre}],
            "note": "greedy, 128 tokens, eryth-prompts-v1, one run per bar; plain: 16-bit KV, full lm_head; drafted: "
                    "each engine's fastest drafted mode per length; n/m = not measured", }


# ---------------------------------------------------------------------------------------------------------- render
def engine_table(rows, slug, cols, key):
    """Plain cells, one row per engine, one column per prompt length."""
    cs = {lab: plain_cells(rows, slug, s) for lab, s in cols}
    cols = [(lab, s) for lab, s in cols if cs[lab]]
    lens = [L for L in LENGTHS if any(cs[lab].get(L) for lab, _ in cols)]
    out = ["| engine | " + " | ".join(short_len(L) for L in lens) + " |", "|---|" + "---|" * len(lens)]
    for lab, _ in cols:
        out.append(f"| {lab} | " + " | ".join(fmt(cs[lab].get(L), key) for L in lens) + " |")
    return "\n".join(out)


def drafted_table(rows, slug, lens=None, lossy_plain=False):
    """Fastest drafted decode per engine (lossy_plain: fastest lossy decode without drafting), one row per
    configuration that is its engine's fastest somewhere."""
    trs, _ = drafted(rows, slug, lossy_plain)
    if not trs:
        return ""
    lens = lens or [L for L in LENGTHS if any(L in c for _, _, c in trs)]
    if lossy_plain:
        out = ["| engine; lossy settings | " + " | ".join(short_len(L) for L in lens) + " |",
               "|---|" + "---|" * len(lens)]
        for lab, _, c in trs:
            out.append(f"| {lab.replace(', no drafting', '')} | "
                       + " | ".join(fmt(c.get(L), "decode_tps") for L in lens) + " |")
        return "\n".join(out)
    out = ["| engine, drafting | " + " | ".join(short_len(L) for L in lens) + " | output vs own plain greedy |",
           "|---|" + "---|" * len(lens) + "---|"]
    for lab, match, c in trs:
        out.append(f"| {lab} | " + " | ".join(fmt(c.get(L), "decode_tps") for L in lens) + f" | {match} |")
    return "\n".join(out)


def plain_vs_best(rows, slug, cols):
    """eryth --exact-plain against the fastest other plain engine, per length where two or more other engines ran:
    (min, max) of the ratio - 1."""
    e = plain_cells(rows, slug, cols[0][1])
    others = [plain_cells(rows, slug, s) for _, s in cols[1:]]
    g = [e[L]["decode_tps"] / max(o[L]["decode_tps"] for o in others if L in o) - 1
         for L in e if sum(L in o for o in others) >= 2]
    return (min(g), max(g)) if g else None


def plain_spread(rows):
    """Decode spread between two exact plain configurations of one engine at one length (same series, any machine):
    (median, max, pairs). eryth has one row per cell, so it has no such pair."""
    by = {}
    for r in rows:
        if r["class"] == "exact" and r["policy"] == "plain" and not r["series"].startswith("llama-bench"):
            by.setdefault((r["machine"], r["series"], r["prompt_length"]), []).append(r["decode_tps"])
    d = sorted(max(v) / min(v) - 1 for v in by.values() if len(v) > 1)
    if not d:
        return None
    mid = d[len(d) // 2] if len(d) % 2 else (d[len(d) // 2 - 1] + d[len(d) // 2]) / 2
    return mid, d[-1], len(d)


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


MACHINE_RE = re.compile(r"(?P<computer>.+?) \((?P<id>Mac[\d,]+)\), Apple (?P<chip>.+?) \((?P<cpu>\d+)-core CPU: "
                        r"(?P<split>[^;]+); (?P<gpu>\d+)-core GPU\), (?P<mem>\d+) GB, (?P<bw>\w+) GB/s rated, "
                        r"macOS (?P<macos>\S+), iogpu.wired_limit_mb (?P<wired>\d+)")


def machine_fields(name):
    m = MACHINE_RE.fullmatch(name)
    if not m:
        sys.exit(f"canon_publish: cannot parse machine name {name!r}")
    return m.groupdict()


def short_machine(name):
    """'M4 Max MacBook Pro (40-core GPU, 48 GB, macOS 26.6.2)'."""
    f = machine_fields(name)
    return f"{f['chip']} {f['computer']} ({f['gpu']}-core GPU, {f['mem']} GB, macOS {f['macos']})"


def machines_table(rows, order):
    ms = machines(rows)
    out = ["| machine | computer | CPU cores | GPU cores | memory | bandwidth (rated) | macOS | `iogpu.wired_limit_mb` |",
           "|---|---|---|---|---|---|---|---|"]
    for slug in order:
        f = machine_fields(ms[slug][1])
        out.append(f"| {f['chip']} | {f['computer']} ({f['id']}) | {f['cpu']} ({f['split']}) | {f['gpu']} | "
                   f"{f['mem']} GB | {f['bw']} GB/s | {f['macos']} | {f['wired']} |")
    return "\n".join(out)


def eryth_w8_table(rows, slug):
    """eryth at 8-bit weights: decode and prefill of the default and --exact-plain, one row each."""
    sets = [(f"{lab}, {what}", cells(rows, slug, s), key)
            for what, key in (("decode", "decode_tps"), ("prefill", "prefill_tps"))
            for lab, s in (("default", "eryth default W8"), ("--exact-plain", "eryth --exact-plain W8"))]
    if not any(c for _, c, _ in sets):
        return ""
    lens = [L for L in LENGTHS if any(L in c for _, c, _ in sets)]
    out = ["| eryth, 8-bit | " + " | ".join(short_len(L) for L in lens) + " |", "|---|" + "---|" * len(lens)]
    for lab, c, key in sets:
        out.append(f"| {lab} | " + " | ".join(fmt(c.get(L), key) for L in lens) + " |")
    return "\n".join(out)


def machine_section(rows, slug, chip, name):
    g4, g8 = gain(rows, slug, "W4"), gain(rows, slug, "W8")
    s = [f"### {chip}", ""]
    if has_eryth022(rows, slug):
        s += [f"![Decode and prefill tok/s on the {chip}](perf-{slug}.svg)", ""]
    s += ["Plain decode, tok/s:", "", engine_table(rows, slug, PLAIN, "decode_tps"), "",
          "Prefill of the same runs, tok/s:", "", engine_table(rows, slug, PLAIN, "prefill_tps"), "",
          "Fastest decode with drafting, tok/s:", "", drafted_table(rows, slug), ""]
    if g4:
        p4 = pgain(rows, slug, "W4")
        s += [f"eryth's default decodes {pct(g4)} faster than `--exact-plain` at 4 bits ({g4[2]} lengths); its "
              f"prefill differs by {p4[0]:+.1%} to {p4[1]:+.1%}.", ""]
    w8 = eryth_w8_table(rows, slug)
    if w8:
        s += ["eryth with 8-bit weights (no other engine ran at 8 bits), tok/s:", "", w8, ""]
        if g8:
            s += [f"At 8 bits the default decodes {pct(g8)} faster than `--exact-plain` ({g8[2]} lengths).", ""]
    lp = drafted_table(rows, slug, lossy_plain=True)
    if lp:
        s += ["Fastest lossy decode without drafting, tok/s:", "", lp, ""]
    return "\n".join(s)


def readme_perf(rows):
    ms = machines(rows)
    head = next((m for m in HEADLINE if m in ms and has_eryth022(rows, m)), None)
    if head is None:
        return "Results on the canonical prompt set are being measured."
    chip, name = ms[head]
    cols = PLAIN[:5]
    vs, sp = plain_vs_best(rows, head, cols), plain_spread(rows)
    lens = [L for L in LENGTHS if any(plain_cells(rows, head, s).get(L) for _, s in cols)]
    out = [f"![Decode and prefill tok/s on the {chip}, eryth vs mometal, filliptm and llama.cpp](docs/perf-{head}.svg)",
           "",
           f"Decode tok/s, {short_machine(name)}, Qwen4-35B-A3B 4-bit, greedy, 128 tokens, the same prompt ids "
           "(`eryth-prompts-v1`) for every engine.", "",
           "**Plain decode** (no drafting; 16-bit KV, full lm_head):", "",
           engine_table(rows, head, cols, "decode_tps"), "",
           "**Fastest decode with drafting** (each engine's fastest drafted mode, lossy or not):", "",
           drafted_table(rows, head, lens), ""]
    if sp:
        out.append(f"- **N=1:** one run per cell, not interleaved. Two exact plain configurations of one engine differed by a median "
                   f"of {sp[0]:.1%} (max {sp[1]:.1%}, {sp[2]} pairs)"
                   + (f"; plain eryth is {vs[0]:+.1%} to {vs[1]:+.1%} from the fastest other engine, a tie."
                      if vs else "."))
    out += ["- **Exact:** token-identical to the engine's own plain greedy output. M5 tensor-op prefill does not "
            "depend on chunking but parts from `--no-nax` at the 10th generated token "
            "([correctness](docs/correctness.md#tensor-op-prefill)).",
            "- **CPU:** eryth's default polls on one core while the GPU works (`QW_SPIN=1`: 6.01 vs 6.70 ms of GPU "
            "time per 2K decode pass on an M4 Max); `QW_SPIN=0` sleeps.",
            "- **Clocks:** eryth in the engine; mometal, filliptm and llama.cpp on the HTTP client; mlx-vlm in Python."]
    if "†" in engine_table(rows, head, cols, "decode_tps") + drafted_table(rows, head, lens):
        out.append("- † marks a cell with no uncontended attempt.")
    others = [ms[m][0] for m in HEADLINE if m in ms and m != head]
    out += ["", (", ".join(others) + ", prefill, 8-bit weights, lossy modes: " if others else
                 "Prefill, 8-bit weights, lossy modes: ") + "[benchmarks](docs/benchmarks.md)."]
    return "\n".join(out)


def readme_install(rows):
    gs = [g for m in machines(rows) for w in ("W4", "W8") if (g := gain(rows, m, w))]
    if not gs:
        return "eryth drafters --model <snapshot dir>              # drafter weights: faster decoding, identical output"
    rng = pct((min(g[0] for g in gs), max(g[1] for g in gs)))
    return f"eryth drafters --model <snapshot dir>              # drafter weights: {rng} faster decoding, identical output"


def results_section(rows):
    ms = machines(rows)
    order = [m for m in HEADLINE if m in ms] + sorted(set(ms) - set(HEADLINE))
    commits = ", ".join(sorted({(r["eryth_commit"] or "")[:7] for r in rows if r["engine"] == "eryth"} - {""}))
    out = [f"All values: Qwen4-35B-A3B, greedy, 128 tokens, `eryth-prompts-v1`, eryth 0.2.2 ({commits}), measured "
           "2026-12-17. Empty cells were not measured. † marks a cell with no uncontended attempt.", "",
           machines_table(rows, order), ""]
    for slug in order:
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
