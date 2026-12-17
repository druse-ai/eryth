#!/usr/bin/env python3
"""Weight bytes read per decoded token (no MTP) for Qwen4-35B-A3B, by category, from file headers only.

  active_bytes.py --gguf FILE.gguf [--gguf OTHER.gguf] [--mlx SNAPSHOT_DIR]

--gguf takes a GGUF file or just its first ~16 MB (the header and tensor table are enough; for example
`curl -r 0-16777215 -o head.bin <hf resolve url>`, or `head -c 16777216` of a shard over ssh).
--mlx takes an MLX safetensors snapshot directory (headers only are read).
Routed experts count 8/256 of each expert tensor; embedding and PLE tables count one row per lookup;
every other tensor counts whole. The MTP layer (GGUF blk.40) and the vision tower are left out.
"""
import argparse, glob, json, os, re, struct, collections

# ggml type id -> (name, block elements, block bytes)
GT = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
      7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
      12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66),
      17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18),
      21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
      25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
      30: ("BF16", 1, 2)}
K_USED, N_EXP, PLE_HEADS = 8, 256, 16


def gguf_tensors(path):
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
    rstr = lambda: f.read(rd("Q")).decode("utf-8", "replace")
    sc = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def skip(t):
        if t in sc: rd(sc[t])
        elif t == 8: rstr()
        elif t == 9:
            at, n = rd("I"), rd("Q")
            for _ in range(n): skip(at)
        else: raise ValueError(f"gguf value type {t}")
    assert f.read(4) == b"GGUF", path
    rd("I"); nt = rd("Q"); nkv = rd("Q")
    for _ in range(nkv):
        rstr(); skip(rd("I"))
    out = []
    for _ in range(nt):
        name = rstr(); dims = [rd("Q") for _ in range(rd("I"))]; tname, be, bb = GT[rd("I")]; rd("Q")
        ne = 1
        for d in dims: ne *= d
        out.append((name, tname, dims, ne // be * bb))
    return out


def cat_gguf(n):
    if n.startswith("blk.40."): return None
    if "_exps" in n: return "routed experts (8 of 256)"
    if "shexp" in n: return "shared expert"
    if "ffn_gate_inp.weight" in n: return "router"
    if ".hc_" in n: return "hyper-connections"
    if n.startswith("output_hc"): return "output HC mixer"
    if n == "output.weight": return "LM head"
    if n == "token_embd.weight": return "token embedding (1 row)"
    if n == "per_layer_token_embd.weight": return "PLE table (16 rows)"
    if ".ple_" in n: return "PLE projections"
    if "indexer" in n: return "QSA indexer projections"
    if re.search(r"\.attn_(q|k|v|output|q_norm|k_norm)\.", n): return "full-attention projections"
    if re.search(r"\.(attn_qkv_gate|ssm_)", n): return "GDN projections"
    return "norms/other"


def cat_mlx(n):
    if "vision" in n: return None
    if "switch_mlp" in n: return "routed experts (8 of 256)"
    if "shared_expert" in n: return "shared expert"
    if ".mlp.gate." in n: return "router"
    if "_hyper_connection." in n: return "hyper-connections"
    if n.startswith("model.hyper_connection_mixer"): return "output HC mixer"
    if n.startswith("lm_head"): return "LM head"
    if n.startswith("model.embed_tokens"): return "token embedding (1 row)"
    if "ngram_embedding" in n: return "PLE table (16 rows)"
    if ".ple." in n: return "PLE projections"
    if "indexer" in n: return "QSA indexer projections"
    if "self_attn" in n: return "full-attention projections"
    if "linear_attn" in n: return "GDN projections"
    return "norms/other"


def active(cat, nbytes, rows):
    if cat == "routed experts (8 of 256)": return nbytes * K_USED / N_EXP
    if cat == "token embedding (1 row)": return nbytes / rows
    if cat == "PLE table (16 rows)": return nbytes / rows * PLE_HEADS
    return nbytes


def from_gguf(path):
    act, tot, types = collections.Counter(), collections.Counter(), collections.defaultdict(set)
    for name, t, dims, nb in gguf_tensors(path):
        c = cat_gguf(name)
        if c is None: continue
        act[c] += active(c, nb, dims[-1]); tot[c] += nb; types[c].add(t)
    return act, tot, types


def from_mlx(d):
    act, tot, types = collections.Counter(), collections.Counter(), collections.defaultdict(set)
    for fn in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with open(fn, "rb") as fh:
            h = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        h.pop("__metadata__", None)
        for k, v in h.items():
            c = cat_mlx(k)
            if c is None: continue
            nb = v["data_offsets"][1] - v["data_offsets"][0]
            act[c] += active(c, nb, v["shape"][0]); tot[c] += nb; types[c].add(v["dtype"])
    return act, tot, types


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", action="append", default=[])
    ap.add_argument("--mlx", action="append", default=[])
    a = ap.parse_args()
    cols = [(os.path.basename(p), from_gguf(p)) for p in a.gguf] + \
           [(os.path.basename(os.path.normpath(p)), from_mlx(p)) for p in a.mlx]
    cats = sorted({c for _, (act, _, _) in cols for c in act}, key=lambda c: -max(x[1][0][c] for x in cols))
    print("active MB per decoded token (types in brackets)")
    for name, _ in cols: print(f"  col: {name}")
    for c in cats:
        cells = "  ".join(f"{act[c] / 1e6:9.2f} [{','.join(sorted(ty[c]))}]" for _, (act, _, ty) in cols)
        print(f"{c:30s} {cells}")
    print(f"{'TOTAL active MB':30s} " + "  ".join(f"{sum(act.values()) / 1e6:9.2f}" for _, (act, _, _) in cols))
    print(f"{'TOTAL file GB (text, no MTP)':30s} " + "  ".join(f"{sum(tot.values()) / 1e9:9.3f}" for _, (_, tot, _) in cols))


if __name__ == "__main__":
    main()
