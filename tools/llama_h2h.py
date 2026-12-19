#!/usr/bin/env python3
"""llama.cpp speed rows for the same-machine head-to-head (docs/benchmarks.md, tools/bench_compare.sh).

Prints one JSON row (last stdout line) so tools/bench.sh can merge in the machine state and append it to
results.jsonl. Stdlib only.

  llama_h2h.py bench --bin DIR --gguf FIRST.gguf --depth 16128 [--length 16384] [--gen 128] [--reps 2]
      llama-bench twice: prefill of a `depth`-token prompt (-p depth -n 0), then decode of `gen` tokens after a
      `depth`-token context (-p 0 -n gen -d depth). Synthetic tokens (llama-bench's own), fa on, all layers on GPU.
      With the canonical prompt set, pass the set's token count as --depth and its nominal length as --length, so
      the row lines up with the id-file rows of the same length (tools/prompts.py).
  llama_h2h.py ids --bin DIR --gguf FIRST.gguf --ids ids.txt [--ctx N] [--gen 128] [--ref ref_tokens.txt] [--extra ARGS] [--env A=1]
                    [--out TOKENS.txt] [--results ROWS.jsonl --tag LABEL]
      starts llama-server on exactly these prompt token ids (the files eryth and mlx-vlm read), one warm-up request,
      then one timed greedy request with cache off and EOS ignored; speed from the server's timings and the client
      wall clock; greedy tokens compared with the mlx-vlm reference tokens when --ref is given.
Every llama.cpp default that matters is passed explicitly: -fa on, -ngl 99, -b 2048, -ub 512, f16 KV, 1 slot.
"""
import argparse, json, os, re, socket, subprocess, sys, time, urllib.request

COMMON = ["-ngl", "99", "-b", "2048", "-ub", "512", "-ctk", "f16", "-ctv", "f16"]


def perf_cores():
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True).stdout)
    except Exception:
        return 4


def build_info(bindir):
    src = os.path.abspath(os.path.join(bindir, "..", ".."))
    try:
        sha = subprocess.run(["git", "-C", src, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        sha = "?"
    return sha


def run_bench(bindir, args):
    cmd = ["/usr/bin/time", "-l", os.path.join(bindir, "llama-bench")] + args + ["-o", "json"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"llama-bench failed: {p.stderr[-2000:]}")
    m = re.search(r"(\d+)\s+maximum resident set size", p.stderr)
    return json.loads(p.stdout), (int(m.group(1)) / 1e9 if m else None)


def cmd_bench(a):
    base = ["-m", a.gguf, "-fa", "1", "-r", str(a.reps), "-ngl", "99", "-b", "2048", "-ub", "512",
            "-ctk", "f16", "-ctv", "f16", "-t", str(a.threads)]
    t0 = time.time()
    pre, rss1 = run_bench(a.bin, base + ["-p", str(a.depth), "-n", "0"])
    dec, rss2 = run_bench(a.bin, base + ["-p", "0", "-n", str(a.gen), "-d", str(a.depth)])
    p, d = pre[0], dec[0]
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kind": "llama-bench", "machine": socket.gethostname(),
           "runtime": "llama.cpp", "llama_commit": p.get("build_commit") or build_info(a.bin),
           "gguf": os.path.basename(a.gguf), "quant": p.get("model_type"), "model_size_gb": round(p["model_size"] / 1e9, 2),
           "depth": a.depth, "gen": a.gen, "reps": a.reps, "prompt_tokens": a.depth,
           "prompt_set": "synthetic (llama-bench)", "prompt_sha256": None, "prompt_pinned": False,
           **({"prompt_length": a.length} if a.length else {}),
           "prefill_tps": round(p["avg_ts"], 2), "prefill_tps_sd": round(p["stddev_ts"], 2),
           "decode_tps": round(d["avg_ts"], 3), "decode_tps_sd": round(d["stddev_ts"], 3),
           "settings": {"fa": 1, "ngl": 99, "n_batch": p.get("n_batch"), "n_ubatch": p.get("n_ubatch"),
                        "type_k": p.get("type_k"), "type_v": p.get("type_v"), "threads": p.get("n_threads"),
                        "backends": p.get("backends")},
           "peak_rss_gb": round(max(x for x in (rss1, rss2) if x), 2) if (rss1 or rss2) else None,
           "wall_s": round(time.time() - t0, 1)}
    print(json.dumps(row))


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r), time.time() - t


def cmd_ids(a):
    ids = [int(x) for x in open(a.ids).read().replace(",", " ").split()]
    # --ctx: the canonical set uses its nominal length (prompt + gen fit by construction); default: the old rule
    ctx = a.ctx or (len(ids) + a.gen + 1024 + 255) // 256 * 256
    log = open(a.log, "w") if a.log else subprocess.DEVNULL
    env = dict(os.environ)
    for kv in a.env.split():
        k, v = kv.split("=", 1)
        env[k] = v
    extra = a.extra.split()
    srv = subprocess.Popen([os.path.join(a.bin, "llama-server"), "-m", a.gguf, "-c", str(ctx), "-fa", "on", "-np", "1",
                            "--host", "127.0.0.1", "--port", str(a.port), "--no-webui", "-t", str(a.threads)] + COMMON
                           + extra, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
    peak = 0
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                sys.exit("llama-server died")
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2).status == 200:
                    break
            except Exception:
                pass
            time.sleep(1)
        load_s = time.time() - t0
        url = f"http://127.0.0.1:{a.port}/completion"
        # warm-up: 1024 prompt tokens + 8 generated, like eryth's --warmup 1024
        post(url, {"prompt": ids[:1024], "n_predict": 8, "temperature": 0, "cache_prompt": False})
        r, wall = post(url, {"prompt": ids, "n_predict": a.gen, "temperature": 0, "top_k": 1, "cache_prompt": False,
                             "ignore_eos": True, "return_tokens": True})
        t_reply = time.time()  # decoding ends just before the (non-streamed) reply: its window for energy
        try:
            rss = subprocess.run(["ps", "-o", "rss=", "-p", str(srv.pid)], capture_output=True, text=True).stdout.strip()
            peak = int(rss) / 1e6 if rss else 0
        except Exception:
            pass
    finally:
        srv.terminate()
        srv.wait()
    tm = r["timings"]
    toks = r.get("tokens") or []
    if a.out:
        open(a.out, "w").write("\n".join(map(str, toks)) + "\n")
    matched = None
    if a.ref and os.path.exists(a.ref):
        ref = [int(x) for x in open(a.ref).read().split()]
        matched = 0
        for x, y in zip(toks, ref):
            if x != y:
                break
            matched += 1
    bufs = {}
    if a.log:
        for line in open(a.log, errors="replace"):
            m = re.search(r"(\w[\w ]*?) buffer size\s*=\s*([\d.]+) MiB", line)
            if m and ("MTL" in line or "Metal" in line or "KV" in line or "compute" in line):
                bufs[m.group(1).strip()[-40:]] = float(m.group(2))
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kind": "llama-server-ids", "machine": socket.gethostname(),
           "runtime": "llama.cpp", "llama_commit": build_info(a.bin), "gguf": os.path.basename(a.gguf),
           "ids": os.path.basename(a.ids), "prompt": len(ids), "gen": tm.get("predicted_n"), "ctx": ctx,
           "prefill_tps": round(tm["prompt_per_second"], 2), "prefill_s": round(tm["prompt_ms"] / 1e3, 3),
           "decode_tps": round(tm["predicted_per_second"], 3), "decode_s": round(tm["predicted_ms"] / 1e3, 3),
           "decode_t0": round(t_reply - tm["predicted_ms"] / 1e3, 3), "decode_t1": round(t_reply, 3),
           "prompt_n_server": tm.get("prompt_n"), "client_wall_s": round(wall, 3),
           "client_tps_overall": round((len(ids) + (tm.get("predicted_n") or 0)) / wall, 2),
           "load_s": round(load_s, 1), "peak_rss_gb": round(peak, 2), **({"buffers_mib": bufs} if bufs else {}),
           "tokens_matched_vs_mlxvlm": matched, "extra_args": a.extra, "server_env": a.env,
           **({"draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted")} if "draft_n" in tm else {}),
           "settings": {"fa": "on", "ngl": 99, "n_batch": 2048, "n_ubatch": 512, "kv": "f16", "slots": 1,
                        "temperature": 0, "cache_prompt": False, "ignore_eos": True, "warmup": "1024 prompt + 8 gen"}}
    if a.tag:
        row["tag"] = a.tag
    if a.results:
        with open(a.results, "a") as f:
            f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("bench", "ids"):
        p = sub.add_parser(name)
        p.add_argument("--bin", required=True, help="llama.cpp build/bin")
        p.add_argument("--gguf", required=True)
        p.add_argument("--gen", type=int, default=128)
        p.add_argument("--threads", type=int, default=perf_cores(),
                       help="CPU threads (default: the performance cores, hw.perflevel0.physicalcpu; 12 on an M4 Max)")
    p = sub.choices["bench"]
    p.add_argument("--depth", type=int, required=True)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--length", type=int, help="nominal length of the canonical prompt this row stands in for")
    p = sub.choices["ids"]
    p.add_argument("--ids", required=True)
    p.add_argument("--ref")
    p.add_argument("--out")
    p.add_argument("--log")
    p.add_argument("--results", help="also append the row to this JSONL file")
    p.add_argument("--tag", help="label stored in the row as \"tag\"")
    p.add_argument("--port", type=int, default=8110)
    p.add_argument("--ctx", type=int, help="server context (-c); default prompt + gen + 1024, rounded up to 256")
    p.add_argument("--extra", default="", help="extra llama-server args, e.g. '--spec-type draft-mtp --spec-draft-n-max 1'")
    p.add_argument("--env", default="", help="extra env for llama-server, e.g. 'LLAMA_DISTILLED=1'")
    a = ap.parse_args()
    {"bench": cmd_bench, "ids": cmd_ids}[a.cmd](a)


if __name__ == "__main__":
    main()
