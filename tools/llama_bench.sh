#!/bin/bash
# llama.cpp baseline: run llama-bench (JSONL output) and print one results row per test, with our field names
# (prefill_tps / decode_tps, prompt, depth, wall time, peak RSS) next to llama-bench's own fields.
# Wrap it in bench.sh to sample the machine and append the rows:
#   IGNORE='llama-bench' ROWS=all tools/bench.sh llama-pp tools/llama_bench.sh LLAMA_BENCH_BIN -m X.gguf -fa 1 -ngl 99 ...
set -euo pipefail
BIN=$1; shift
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
/usr/bin/time -l -o "$T/time.txt" "$BIN" "$@" -o jsonl > "$T/raw.jsonl"
python3 - "$T" "$BIN" "$*" <<'PY'
import json, re, socket, sys, time
t, binary, args = sys.argv[1:4]
rss = re.search(r"(\d+)\s+maximum resident set size", open(t + "/time.txt").read())
for line in open(t + "/raw.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    pp, tg, depth = r["n_prompt"], r["n_gen"], r.get("n_depth", 0)
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kind": "llama-bench", "machine": socket.gethostname(),
           "gpu": r.get("gpu_info"), "cmd": f"{binary} {args} -o jsonl",
           "model": r.get("model_filename", "").rsplit("/", 1)[-1], "prompt": pp, "gen": tg, "depth": depth,
           "prefill_tps": r["avg_ts"] if pp else None, "decode_tps": r["avg_ts"] if tg else None,
           "stddev_tps": r["stddev_ts"], "reps": len(r.get("samples_ns", [])),
           "wall_s_timed": sum(r.get("samples_ns", [])) / 1e9, "tokens_generated": tg * len(r.get("samples_ns", [])),
           "peak_ctx": depth + pp + tg, "peak_rss_gb_process": int(rss.group(1)) / 1e9 if rss else None,
           "llama": r}
    print(json.dumps(row))
PY
