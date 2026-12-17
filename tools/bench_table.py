#!/usr/bin/env python3
"""Print a markdown speed table (decode and prefill tok/s by prompt length, one column per configuration) from rows.

  bench_table.py RESULTS.jsonl [--since TS] [--machine TEXT]

A column is one engine kind on one machine with one configuration: build, weights, KV cache type, engine settings,
prompt set and the experimenter's tag (the fields of config_key below that a row has). Rows that differ in any of these are never
merged into one column; the column headers name the fields that tell columns of the same engine apart.

The prompt length is the nominal length of the canonical prompt set (`prompt_length`, recorded by tools/bench.sh;
the exact token count is listed under the table). For older rows it comes from the ids file name for eryth, mlx-vlm and llama-server-ids rows (ids_16384.txt -> 16384),
and for llama-bench rows from `depth`, or from `prompt` for a prefill-only test (-p N -n 0, where depth is 0). Within
one column and length, each value comes from the last uncontended row that has it, else the last row; a value from a
contended row (a foreign process at >= 20% CPU during it) is marked with a dagger. If one column has rows with
different exact prompt token counts at the same length (different prompts), the script stops: narrow the selection.
"""
import argparse
import json
import re
import sys

ENGINES = [("eryth", "eryth"), ("mlx-vlm", "mlx-vlm"), ("llama-bench", "llama.cpp (llama-bench, synthetic tokens)"),
           ("llama-server-ids", "llama.cpp (llama-server, same ids)")]


def depth_of(r):
    if r.get("prompt_length"):  # canonical prompt set (tools/prompts.py): the nominal length, recorded by bench.sh
        return int(r["prompt_length"])
    m = re.search(r"_(\d+)\.txt$", r.get("ids") or "")
    if m:
        return int(m.group(1))
    if r.get("kind") == "llama-bench":
        if r.get("depth"):
            return int(r["depth"])
        if r.get("prompt"):  # tools/llama_bench.sh prefill row: -p N -n 0 has depth 0
            return int(r["prompt"])
    return None


def kv_of(r):
    """KV cache type: eryth kv_bits/bk_bits, llama.cpp type_k/type_v or -ctk/-ctv, mlx-vlm bf16 (its default)."""
    k = r.get("kind")
    if k == "eryth":
        kv = r.get("kv_bits") or 16  # rows from before --kv existed are 16-bit
        return f"kv{kv}" + (f"/bk{r['bk_bits']}" if r.get("bk_bits") not in (None, kv) else "")
    if k in ("llama-bench", "llama-server-ids"):
        st = r.get("settings") if isinstance(r.get("settings"), dict) else {}
        ctk = st.get("type_k") or st.get("kv")
        ctv = st.get("type_v") or st.get("kv")
        cmd = r.get("cmd") or ""
        m, n = re.search(r"-ctk\s+(\S+)", cmd), re.search(r"-ctv\s+(\S+)", cmd)
        ctk, ctv = ctk or (m and m.group(1)) or "f16", ctv or (n and n.group(1)) or "f16"  # llama.cpp default f16
        return f"{ctk}/{ctv}"
    return "bf16"


def settings_of(r):
    """Engine settings that change speed, as a stable string (not prompt length, ctx or repetitions)."""
    keep = ("bits", "nsg", "spec", "gen", "warmup", "prefill_step_size", "max_mb_per_buffer", "prefill_path", "cmax")
    s = {k: r.get(k) for k in keep if r.get(k) is not None}
    if r.get("kind") == "llama-bench":
        s.pop("gen", None)  # the prefill and decode tests of one llama-bench run are separate rows
    st = r.get("settings")
    if isinstance(st, dict):
        s.update({k: v for k, v in st.items() if k not in ("type_k", "type_v", "kv")})
    cmd = r.get("cmd") or ""
    if cmd:  # llama_bench.sh rows: the flags except the per-test -p/-n/-d/-r/-o and the KV type (in kv_of)
        s["flags"] = re.sub(r"\s-(p|n|d|r|o|ctk|ctv)\s+\S+", "", " " + cmd).strip()
    return json.dumps(s, sort_keys=True)


def config_key(r):
    build = json.dumps([r.get("engine_binary_sha1"), r.get("engine_src_sha1"), r.get("mlx_vlm_version"),
                        r.get("mlx_version"), r.get("llama_commit")], sort_keys=True)
    weights = r.get("weights") or r.get("gguf") or r.get("model") or ""
    return (r.get("machine") or "", r["kind"], build, weights, kv_of(r), settings_of(r), r.get("tag") or "",
            r.get("h2h") or "", r.get("prompt_set") or "")


FIELD_NAMES = ["machine", "kind", "build", "weights", "KV", "settings", "tag", "run", "prompts"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--since", default="", help="only rows with ts >= this (ISO 8601, as in the rows)")
    ap.add_argument("--machine", default="", help="only rows whose machine field contains this")
    a = ap.parse_args()
    cells = {}  # (config, depth) -> rows in file order
    for line in open(a.results):
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if r.get("ts", "") < a.since or a.machine not in (r.get("machine") or ""):
            continue
        d = depth_of(r)
        if d is None or r.get("kind") not in dict(ENGINES):
            continue
        cells.setdefault((config_key(r), d), []).append(r)

    for (cfg, d), rows in cells.items():
        exact = {r.get("prompt") for r in rows if r["kind"] != "llama-bench" and r.get("prompt")}
        if len(exact) > 1:
            sys.exit(f"bench_table: {cfg[1]} rows at length {d} with the same configuration read different prompts "
                     f"({sorted(exact)} tokens); select one set with --since/--machine")

    order = [k for k, _ in ENGINES]
    cfgs = sorted({c for c, _ in cells}, key=lambda c: (c[0], order.index(c[1]), c))
    depths = sorted({d for _, d in cells})

    def label(c):
        same_kind = [o for o in cfgs if o[1] == c[1]]
        diff = [i for i in range(len(c)) if i != 1 and len({o[i] for o in cfgs}) > 1
                and (i == 0 or len({o[i] for o in same_kind}) > 1)]
        name = dict(ENGINES)[c[1]]
        parts = []
        for i in diff:
            v = c[i]
            if FIELD_NAMES[i] == "settings":  # only the settings that differ between columns of this engine
                mine, others = json.loads(v), [json.loads(o[i]) for o in same_kind]
                v = ", ".join(f"{k} {x}" for k, x in mine.items() if len({json.dumps(o.get(k)) for o in others}) > 1)
            parts.append(f"{FIELD_NAMES[i]} {v}" if FIELD_NAMES[i] not in ("machine", "KV") else v)
        return name + (f" [{'; '.join(p for p in parts if p)}]" if parts else "")

    def cell(c, d, field):
        rows = [r for r in cells.get((c, d), []) if r.get(field) is not None]
        if not rows:
            return ""
        clean = [r for r in rows if not r.get("contended")]
        r = (clean or rows)[-1]
        v = float(r[field])
        s = f"{v:,.1f}" if v < 1000 else f"{v:,.0f}"
        return s + (" †" if r.get("contended") else "")

    head = ["prompt"] + [f"decode, {label(c)}" for c in cfgs] + [f"prefill, {label(c)}" for c in cfgs]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for d in depths:
        row = [f"{d:,}"] + [cell(c, d, "decode_tps") for c in cfgs] + [cell(c, d, "prefill_tps") for c in cfgs]
        print("| " + " | ".join(row) + " |")
    print("\nAll values tok/s, one row each (llama-bench: the mean of its -r runs). † = contended row (a foreign process "
          "at >= 20% CPU during it). llama-bench uses its own synthetic tokens, not the prompt ids.")
    for c in cfgs:
        exact = sorted({r.get("prompt") for (cc, _), rows in cells.items() if cc == c for r in rows
                        if r.get("prompt") and r["kind"] != "llama-bench"})
        if exact:
            print(f"{label(c)}: exact prompt lengths {', '.join(f'{p:,}' for p in exact)}")


if __name__ == "__main__":
    main()
