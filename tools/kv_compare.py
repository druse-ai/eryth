#!/usr/bin/env python3
"""8-bit KV cache vs bf16 on one prompt, through `eryth serve` (stdlib only). One engine per run, so each run is
one GPU-lock hold:

  kv_compare.py --kv 16 --save DIR --model M --ids ids.txt [--ctx N|0=auto] [--gen 64]   # reference run
  kv_compare.py --kv 8  --ref DIR  --model M --ids ids.txt [--ctx N|0=auto] [--gen 64]   # compared to it
  kv_compare.py --kv 8             --model M --ids ids.txt ...                           # speed + output only
  kv_compare.py --kv 16 --no-nax --save DIR ... ; kv_compare.py --kv 16 --ref DIR ...    # tensor-op prefill vs not

Each run:
  - reports ctx (auto unless --ctx) and kv_bytes_per_token from `info`;
  - warm-up prefill (1024 tokens), reset, then the timed prefill of the whole prompt (batched path);
  - free-running greedy generation of --gen tokens (decode speed; the ids are in the row);
  - teacher-forced: the kv16 greedy tokens are fed one by one; at every step the next-token distribution is
    saved (--save) or compared with the saved one (--ref): argmax agreement, max |logprob diff| over the full
    vocab and over the kv16 top-20, KL(kv16 || kv8). Step 0 is the next token after the prompt.
Prints one JSON row (kind kv_run or kv_compare) for tools/bench.sh, with wall time.
"""
import argparse
import array
import json
import math
import os
import socket
import subprocess
import sys
import time


class Engine:
    def __init__(self, exe, model, ctx, kv, nsg=0, no_nax=False, dump_dir=None):
        args = [exe, "serve", "--preset", "none", "--model", model, "--kv", str(kv), "--ctx", str(ctx) if ctx else "auto"]
        args += ["--nsg", str(nsg)] if nsg else []
        args += ["--no-nax"] if no_nax else []
        args += ["--dump-dir", dump_dir] if dump_dir else []
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def __call__(self, **req):
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            sys.exit(f"engine exited (cmd {req.get('cmd')})")
        r = json.loads(line)
        if not r.get("ok"):
            sys.exit(f"{req.get('cmd')} failed: {r}")
        return r

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=60)


def logsoftmax(path):
    v = array.array("f")
    with open(path, "rb") as f:
        v.frombytes(f.read())
    m = max(v)
    lse = m + math.log(math.fsum(math.exp(x - m) for x in v))
    return array.array("d", (x - lse for x in v))


def argmax(v):
    return max(range(len(v)), key=v.__getitem__)  # first maximum, like the engine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--kv", type=int, required=True)
    ap.add_argument("--save", help="reference run: save results and per-step logits here")
    ap.add_argument("--ref", help="compare against a --save dir")
    ap.add_argument("--exe", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "eryth"))
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--nsg", type=int, default=0, help="simdgroups per threadgroup (0 = the engine's default)")
    ap.add_argument("--no-nax", action="store_true", help="prefill matmuls without the tensor ops (M5+)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t_start = time.time()
    ids = [int(x) for x in open(a.ids).read().replace(",", " ").split()]
    ref = json.load(open(os.path.join(a.ref, "run.json"))) if a.ref else None
    if a.save:
        os.makedirs(a.save, exist_ok=True)
    e = Engine(a.exe, a.model, a.ctx, a.kv, a.nsg, a.no_nax, a.save or a.ref)
    info = e(cmd="info")
    e(cmd="prefill", ids=ids[: min(1024, len(ids) - 1)])  # warm-up: first GPU touch of weights and buffers
    e(cmd="reset")
    p = e(cmd="prefill", ids=ids)
    e(cmd="snapshot", name="prompt")
    g = e(cmd="generate", max_tokens=a.gen, temperature=0)
    e(cmd="restore", name="prompt")
    run = {"ctx": info["ctx"], "kv_bits": info["kv_bits"], "bk_bits": info["bk_bits"],
           "kv_bytes_per_token": info["kv_bytes_per_token"], "prefill_tps": p["prompt_tps"], "prefill_ms": p["prompt_ms"],
           "decode_tps": g["predicted_tps"], "decode_n": g["predicted_n"], "greedy": g["ids"], "nax": info.get("nax")}
    steps, tf = [], []
    if a.save or a.ref:
        tmp = os.path.join(a.save or a.ref, f"cmp_kv{a.kv}.bin")
        for i in range(a.gen):
            if a.save:
                f = os.path.join(a.save, f"step_{i}.bin")
                e(cmd="logits", k=1, dump=os.path.basename(f))
                t = argmax(logsoftmax(f))
                tf.append(t)
            else:
                e(cmd="logits", k=1, dump=os.path.basename(tmp))
                lp, lr = logsoftmax(tmp), logsoftmax(os.path.join(a.ref, f"step_{i}.bin"))
                t = ref["tf_tokens"][i]
                top = sorted(range(len(lr)), key=lambda j: -lr[j])[:20]
                steps.append({"agree": argmax(lp) == t, "max": max(abs(x - y) for x, y in zip(lr, lp)),
                              "top20": max(abs(lr[j] - lp[j]) for j in top),
                              "kl": math.fsum(math.exp(x) * (x - y) for x, y in zip(lr, lp))})
            e(cmd="prefill", ids=[t])
        if a.ref:
            os.remove(tmp)
    e.close()
    run["tf_tokens"] = tf
    if a.save:
        json.dump(run, open(os.path.join(a.save, "run.json"), "w"))
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kind": "kv_compare" if ref else "kv_run",
           "machine": socket.gethostname(), "ids": os.path.basename(a.ids), "prompt": len(ids), "gen": a.gen,
           "kv_bits": a.kv, "ctx": run["ctx"], "kv_bytes_per_token": run["kv_bytes_per_token"],
           "bk_bits": run["bk_bits"], "prefill_tps": run["prefill_tps"], "prefill_s": run["prefill_ms"] / 1e3,
           "decode_tps": run["decode_tps"], "greedy": run["greedy"], "wall_s": round(time.time() - t_start, 1),
           "env": {k: v for k, v in os.environ.items() if k.startswith("QW_")}, "nsg": a.nsg or None,
           "nax": run["nax"], "tag": a.tag}
    msg = (f"[kv_compare] {row['ids']} kv{a.kv}: ctx {run['ctx']}, prefill {run['prefill_tps']:.0f} tok/s "
           f"({run['prefill_ms'] / 1e3:.0f} s), decode {run['decode_tps']:.1f} tok/s")
    if ref:
        st = steps
        g16, g8 = ref["greedy"], run["greedy"]
        prefix = 0
        while prefix < min(len(g16), len(g8)) and g16[prefix] == g8[prefix]:
            prefix += 1
        row.update({"ref_kv16": {x: ref.get(x) for x in ("ctx", "kv_bits", "kv_bytes_per_token", "prefill_tps", "decode_tps", "nax")},
                    "next_token_same": st[0]["agree"], "next_token_max_logprob_diff": st[0]["max"],
                    "next_token_top20_logprob_diff": st[0]["top20"], "next_token_kl": st[0]["kl"],
                    "tf_agree": sum(s["agree"] for s in st), "tf_steps": len(st),
                    "tf_max_logprob_diff": max(s["max"] for s in st),
                    "tf_top20_logprob_diff_max": max(s["top20"] for s in st),
                    "tf_top20_logprob_diff_mean": sum(s["top20"] for s in st) / len(st),
                    "tf_kl_mean": sum(s["kl"] for s in st) / len(st), "tf_kl_max": max(s["kl"] for s in st),
                    "greedy_prefix": prefix, "greedy_same_positions": sum(x == y for x, y in zip(g16, g8))})
        msg += (f"; vs kv16: next token same {row['next_token_same']} (top-20 |dlp| {row['next_token_top20_logprob_diff']:.3g}),"
                f" teacher-forced agree {row['tf_agree']}/{len(st)}, KL mean {row['tf_kl_mean']:.3g},"
                f" greedy prefix {prefix}/{a.gen}")
    print(msg, file=sys.stderr)
    print(json.dumps(row))


if __name__ == "__main__":
    main()
