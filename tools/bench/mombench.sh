#!/bin/bash
# mometal bench as one JSON row (last stdout line) for tools/bench.sh: mombench.sh PROMPT_TOKENS MAX_SEQ
# (tools/bench_compare.sh WHAT=mometal with MOMBENCH=tools/bench/mombench.sh). Exact mode: 16-bit KV, --invariant, no
# ANE, no DFlash, no prompt lookup. mometal builds its own prompt of PROMPT_TOKENS tokens (not the canonical ids), so
# these rows are not in the published tables.
# Env: MOMETAL (binary), MLX (4-bit snapshot), TAG, MOMOUT (dir for its raw output)
set -euo pipefail
P=$1; S=$2
: "${MOMETAL:?}" "${MLX:?}" "${MOMOUT:?}"
mkdir -p "$MOMOUT"
t0=$(python3 -c "import time; print(time.time())")
/usr/bin/time -l "$MOMETAL" bench "$MLX" --prompt-tokens "$P" --gen-tokens 128 --kv-bits 16 --invariant --max-seq "$S" \
  --ane-models off --no-dflash --no-pld > "$MOMOUT/mom_$S.out" 2> "$MOMOUT/mom_$S.err"
t1=$(python3 -c "import time; print(time.time())")
python3 - "$MOMOUT/mom_$S.out" "$MOMOUT/mom_$S.err" "$t0" "$t1" "$P" "$S" <<'PY'
import json, os, re, socket, sys, time
out = open(sys.argv[1]).read() + open(sys.argv[2]).read()
pf = re.search(r"Prefill:\s+(\d+) tok in ([\d.]+) ms wall \(([\d.]+) tok/s \| gpu ([\d.]+) ms\)", out)
dc = re.search(r"Decode:\s+(\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s \| avg ([\d.]+) ms/tok \| min ([\d.]+) ms/rnd \| max ([\d.]+) ms/rnd\)", out)
rss = re.search(r"(\d+)\s+maximum resident set size", out)
if not (pf and dc):
    sys.exit("mombench: no Prefill/Decode lines in mometal output")
row = {"kind": "mometal-bench", "tag": os.environ.get("TAG", ""),
       "engine_version": "mometal d757431 (github.com/tinjakr/mometal, MIT)", "machine": socket.gethostname().split(".")[0],
       "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
       "cmd": "mometal bench MODEL --prompt-tokens %s --gen-tokens 128 --kv-bits 16 --invariant --max-seq %s --ane-models off --no-dflash --no-pld" % (sys.argv[5], sys.argv[6]),
       "prompt": int(pf.group(1)), "prompt_set": "synthetic (mometal bench)",
       "prompt_note": "mometal bench synthetic prompt of the same token count (not the canonical ids)",
       "prefill_s": float(pf.group(2)) / 1e3, "prefill_tps": float(pf.group(3)), "prefill_gpu_ms": float(pf.group(4)),
       "gen": int(dc.group(1)), "tokens_generated": int(dc.group(1)), "decode_s": float(dc.group(2)) / 1e3,
       "decode_tps": float(dc.group(3)), "ms_per_token": float(dc.group(4)), "min_ms_per_round": float(dc.group(5)),
       "max_ms_per_round": float(dc.group(6)), "peak_ctx": int(pf.group(1)) + int(dc.group(1)),
       "wall_s": round(float(sys.argv[4]) - float(sys.argv[3]), 2),
       "peak_rss_gb": round(int(rss.group(1)) / 1e9, 2) if rss else None, "kv_bits": 16, "exact": True, "ctx": int(sys.argv[6])}
print(json.dumps(row))
PY
