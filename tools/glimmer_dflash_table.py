#!/usr/bin/env python3
"""Markdown tables for docs/muse-glimmer-dflash.md from glimmer_dflash_rows.py output: glimmer_dflash_table.py OUT.jsonl

Rule for every cell: the median over the repeats of the runs rowguard did not mark contended (contended runs are
counted below the tables), with [min-max]; a speedup is the ratio of the medians to the same table's plain eryth.

Table 1, decode tokens/s per prompt: eryth plain; eryth DFlash 2 alone, bit-identical (`dflash`); eryth DFlash 2 and
prompt lookup, bit-identical (`pld`, `--fast-verify 0`); eryth's default (`default`; on M5 tensor-op verify);
llama.cpp plain (`plain_llama`); llama.cpp's fastest drafting mode for that prompt by median (DFlash 2 or DFlash 2 +
n-gram, n 7 or 15); and the median tokens per verify round of the default (else `pld`, else `dflash`). Table 2,
tokens per joule per mode (decode tokens / decode energy, tools/power_log.py), when the rows carry energy; "*" marks a
cell whose median run saw fewer than 4 power updates (a decode of about 3 s or less). Then how many uncontended drafted
outputs equal their repeat's plain output, per mode, and llama.cpp's drafted outputs against its own plain output.
"""
import json
import statistics as st
import sys

ERYTH = [("plain", "plain"), ("dflash", "DFlash 2 alone, bit-identical"), ("pld", "drafted, bit-identical (`--fast-verify 0`)"),
         ("default", "drafted (default)")]


def contended(o):
    g = o["row"].get("rowguard") or {}
    return bool(g.get("contended")) or any(g.get(k) for k in ("contended_pid_rule", "contended_disk", "contended_probe",
                                                                  "contended_thermal"))


def ecell(mine, mode):  # tokens per joule; "*" when the median run saw fewer than 4 power updates in its window
    e = [o["energy"] for o in mine if o["mode"] == mode and not contended(o) and (o.get("energy") or {}).get("tokens_per_j")]
    if not e:
        return "-"
    return cell([x["tokens_per_j"] for x in e], "{:.2f}") + ("*" if st.median(x["updates"] for x in e) < 4 else "")


def cell(v, fmt="{:.1f}"):
    return f"{fmt.format(st.median(v))} [{fmt.format(min(v))}-{fmt.format(max(v))}]" if v else "-"


def main():
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    names = list(dict.fromkeys(o["prompt_ids"] for o in rows))
    present = {o["mode"] for o in rows}
    em = [(m, lab) for m, lab in ERYTH if m in present]
    llama_d = sorted(m for m in present if m.startswith("llama"))
    has_e = any((o.get("energy") or {}).get("tokens_per_j") for o in rows)

    def val(mine, mode, key):
        if key == "tokens_per_j":
            return [o["energy"]["tokens_per_j"] for o in mine if o["mode"] == mode and not contended(o)
                    and (o.get("energy") or {}).get("tokens_per_j")]
        return [o["row"][key] for o in mine if o["mode"] == mode and not contended(o)]

    def best_llama(mine):
        b = None
        for m in llama_d:
            v = val(mine, m, "decode_tps")
            if v and (b is None or st.median(v) > st.median(b[1])):
                b = (m, v)
        return b

    def label(m):
        n = m[len("llamang"):] if m.startswith("llamang") else m[len("llama"):]
        return f"{'DFlash 2 + n-gram' if m.startswith('llamang') else 'DFlash 2'}, n {n}"

    hdr = ["prompt (tokens)"] + [lab for _, lab in em] + (["llama.cpp plain"] if "plain_llama" in present else []) \
        + (["llama.cpp drafted (fastest)"] if llama_d else []) + ["tokens per round"]
    out = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    nc = 0
    for n in names:
        mine = [o for o in rows if o["prompt_ids"] == n]
        nc += sum(contended(o) for o in mine)
        p = val(mine, "plain", "decode_tps")
        pm = st.median(p) if p else None
        cells = [f"{int(n.split('_')[1]) // 1024}K ({mine[0]['row']['prompt']:,})"]
        for m, _ in em:
            v = val(mine, m, "decode_tps")
            cells.append(cell(v) + (f" ({st.median(v) / pm:.2f}x)" if v and pm and m != "plain" else ""))
        if "plain_llama" in present:
            cells.append(cell(val(mine, "plain_llama", "decode_tps")))
        if llama_d:
            b = best_llama(mine)
            cells.append(f"{cell(b[1])} ({label(b[0])})" if b else "-")
        tm = next((m for m in ("default", "pld", "dflash") if m in present), None)
        tp = val(mine, tm, "tokens_per_round") if tm else []
        cells.append(f"{st.median(tp):.2f}" if tp else "-")
        out.append("| " + " | ".join(cells) + " |")
    if has_e:
        out += ["", "Tokens per joule (decode):", ""]
        hdr = ["prompt"] + [lab for _, lab in em] + (["llama.cpp plain"] if "plain_llama" in present else []) \
            + (["llama.cpp drafted (fastest)"] if llama_d else [])
        out += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for n in names:
            mine = [o for o in rows if o["prompt_ids"] == n]
            cells = [f"{int(n.split('_')[1]) // 1024}K"] + [ecell(mine, m) for m, _ in em]
            if "plain_llama" in present:
                cells.append(ecell(mine, "plain_llama"))
            if llama_d:
                b = best_llama(mine)
                cells.append(ecell(mine, b[0]) if b else "-")
            out.append("| " + " | ".join(cells) + " |")
    same = {}
    for o in rows:
        if o.get("identical_to_plain") is not None and not contended(o):
            k = "llama.cpp drafted" if o["mode"].startswith("llama") else o["mode"]
            s = same.setdefault(k, [0, 0])
            s[0] += bool(o["identical_to_plain"])
            s[1] += 1
    own = [o["identical_to_own_plain"] for o in rows if o.get("identical_to_own_plain") is not None and not contended(o)]
    out += ["", "Output equal to the repeat's plain eryth output: " + "; ".join(f"{k} {a} of {b}" for k, (a, b) in same.items())
            + (f". llama.cpp drafted equal to llama.cpp plain: {sum(own)} of {len(own)}" if own else "")
            + f". Runs rowguard marked contended (left out): {nc}."]
    print("\n".join(out))


if __name__ == "__main__":
    main()
