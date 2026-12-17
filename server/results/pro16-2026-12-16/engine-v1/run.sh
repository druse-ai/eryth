#!/bin/bash
# Python vs Rust eryth server on the same engine build (build/qwen4e) and weights: the same greedy chats through
# both (chat_check.py). Run under the GPU lock: lockf -k ~/qwen4-engine/.gpu.lock bash run.sh
set -euo pipefail
cd ~/qwen4-engine/eryth-rust-check
M=~/qwen4-engine/hf/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/8f55c0174eea7d6ee46ccaefdc1b59b219800209
E=~/qwen4-engine/eryth-rust-check/qwen4e-stream  # protocol v1 (streaming) engine, built from the ai-research tree
PY=~/qwen4-engine/engine/server/.venv/bin/python
PORT=8197
state() {
  { echo "== $1 $(date '+%F %T')"; uptime; memory_pressure | tail -1; sysctl -n vm.swapusage
    top -l 1 -n 8 -o cpu -stats pid,command,cpu,mem | tail -9; } >> state.txt
}
serve() {  # name, server command...
  local name=$1; shift
  "$@" --model "$M" --engine "$E" --ctx auto --port $PORT 2> "$name.log" &
  local pid=$!
  for _ in $(seq 600); do curl -sf -o /dev/null http://127.0.0.1:$PORT/health && break; sleep 0.5; done
  python3 chat_check.py --url http://127.0.0.1:$PORT --out "$name.jsonl" --stream ${AGAINST:+--against "$AGAINST"} \
    | tee "$name.out" || true
  kill $pid; wait $pid || true
}
echo "machine: $(sysctl -n hw.model) $(sysctl -n machdep.cpu.brand_string) $(sysctl -n hw.perflevel0.physicalcpu)P+$(sysctl -n hw.perflevel1.physicalcpu)E CPU, $(( $(sysctl -n hw.memsize) / 1073741824 )) GB, macOS $(sw_vers -productVersion), iogpu.wired_limit_mb=$(sysctl -n iogpu.wired_limit_mb)" > state.txt
system_profiler SPDisplaysDataType | grep -E "Chipset|Cores" >> state.txt
state start
serve python "$PY" pyserver/server.py
state between
AGAINST=python.jsonl serve rust ./eryth-server
state end
echo done
