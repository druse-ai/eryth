#!/usr/bin/env python3
"""Rows and table for tools/glimmer_dflash_bench.sh: glimmer_dflash_rows.py BENCH_DIR PROMPTS_DIR OUT_JSONL

Writes one JSON row per run: host, eryth commit, prompt ids SHA-256, model and drafter shard SHA-256s, whether the
drafted output is identical to the plain output of its repeat, and the CLI's own row. Prints, per prompt, the median
decode tokens/s of each mode over the repeats with [min-max], the speedup of the medians, the median tokens per round
and the first repeat's acceptance at draft positions 1-4. Mode "fast" (FAST=1: --fast-verify) gets the same fields
as "dflash" and its own column, and so do "pld" (PLD=N: prompt lookup) and "default" (DEFAULT=1). Modes "llama<N>" (LLAMA_BIN: llama-server, draft-dflash2, --spec-draft-n-max N) get
their own column with llama.cpp's draft counts, as do "llamang<N>" (draft-dflash2,ngram-simple), and the drafter GGUF's SHA-256. Runs rowguard marked contended (ROWGUARD=1) are left out of the medians and counted.
"""
import json, sys, os, hashlib, statistics as st
d, pdir, outp = sys.argv[1], sys.argv[2], sys.argv[3]
man = json.load(open(os.path.join(d, "manifest.json")))
dsha = {}
for l in open(os.path.join(d, "drafter_sha256.txt")):
    h, p = l.split(None, 1); dsha[os.path.basename(p.strip())] = h
rows = [json.loads(l) for l in open(os.path.join(d, "rows.jsonl"))]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import power_log  # noqa: E402
plogs = sorted(f for f in os.listdir(d) if f.startswith("power_") and f.endswith(".jsonl"))
plog_rows = [json.loads(l) for f in plogs for l in open(os.path.join(d, f)) if l.strip()]
out = []
for r in rows:
    name, rep, mode = r["tag"].split()
    llama = mode.startswith("llama") or mode == "plain_llama"
    drafted = mode in ("dflash", "fast", "pld", "default") or mode.startswith("llama")
    txt = lambda m: open(os.path.join(d, f"{name}_{rep}_{m}.txt")).read()  # noqa: E731
    same = drafted and txt("plain") == txt(mode)
    # llama.cpp's drafted output against its own plain output (plain_llama), when the bench ran it
    own = txt("plain_llama") == txt(mode) if drafted and llama and os.path.exists(os.path.join(d, f"{name}_{rep}_plain_llama.txt")) else None
    o = {"kind": "glimmer-dflash", "prompt_set": "eryth-prompts-v1 (Glimmer tokenizer)", "prompt_ids": name, "repeat": int(rep[1:]),
         "mode": mode, "host": {k: man[k] for k in ("machine", "chip", "gpu_cores", "memory_gb", "macos", "macos_build")},
         "ids_sha256": hashlib.sha256(open(os.path.join(pdir, name + ".txt"), "rb").read()).hexdigest(),
         "eryth_commit": man.get("eryth_commit"), "model_sha256": man.get("model_sha256"), "drafter": (("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" if llama else "Muse-Glimmer-1.5-30B-INT4-assistant") if drafted else None),
         "drafter_sha256": ({k: v for k, v in dsha.items() if k.endswith(".gguf")} if llama
                            else {k: v for k, v in dsha.items() if not k.endswith(".gguf")}) if drafted else None, "identical_to_plain": same if drafted else None, **({"identical_to_own_plain": own} if own is not None else {}), "row": r}
    if plogs and "decode_t0" in r:  # POWER=1: decode energy from the power logs, tokens per joule
        e = power_log.energy_rows(plog_rows, r["decode_t0"], r["decode_t1"])
        n = r["decode_tps"] * r["decode_s"]
        o["energy"] = {**e, "decode_tokens": round(n), "tokens_per_j": round(n / e["energy_j"], 4) if e["energy_j"] else None,
                       "probe": "SMC system power (PSTR), tools/power_log.py"}
    out.append(o)
with open(outp, "w") as f:
    for o in out: f.write(json.dumps(o) + "\n")
names = []
for o in out:
    if o["prompt_ids"] not in names: names.append(o["prompt_ids"])
def clean(o):  # rowguard marks a run with "contended" or one of its contended_<rule> verdicts
    return not any(v for k, v in (o["row"].get("rowguard") or {}).items() if k.startswith("contended"))
def cell(v): return f"{st.median(v):.1f} [{min(v):.1f}-{max(v):.1f}]" if v else "-"
for n in names:
    mine = [o for o in out if o["prompt_ids"] == n]
    def g(mode, k): return [o["row"][k] for o in mine if o["mode"] == mode and clean(o)]
    p, line = g("plain", "decode_tps"), ""
    modes = ["dflash", "fast", "pld", "default"] + sorted({o["mode"] for o in mine if o["mode"].startswith("llama")},
                                               key=lambda m: (m.startswith("llamang"), int(m.lstrip("lamng"))))
    for mode in modes:
        q = g(mode, "decode_tps")
        if not q: continue
        ident = sum(bool(o["identical_to_plain"]) for o in mine if o["mode"] == mode)
        if mode.startswith("llama"):
            dn, da = g(mode, "draft_n"), g(mode, "draft_n_accepted")
            extra = f" accepted {sum(da)}/{sum(dn)} drafts"
        else:
            extra = f" tpr {st.median(g(mode, 'tokens_per_round')):.2f} acc={[o['row']['accept_at'][:4] for o in mine if o['mode'] == mode][0]}"
        line += (f" | {mode} {cell(q)} x{st.median(q) / st.median(p):.2f}{extra}"
                 f" identical {ident}/{sum(o['mode'] == mode for o in mine)}")
    nc = sum(not clean(o) for o in mine)
    print(f"{n} prompt={mine[0]['row']['prompt']} plain {cell(p)}{line} N={len(p)} contended={nc}")
