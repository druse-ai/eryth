#!/bin/bash
# What `eryth serve --private` leaves in memory after a purge, on models of random weights (tools/synthetic_model.py):
# searches the process's memory and its GPU buffers for the chats. Needs a GPU, 200 MB of disk and about 10 seconds.
#   tools/purge_check.sh [ERYTH_BINARY]
set -euo pipefail
cd "$(dirname "$0")/.."
bin=${1:-build/eryth}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
run() {
  echo "== $*"
  "$bin" selftest-purge "$@" 2> "$tmp/log" || { tail -20 "$tmp/log" >&2; exit 1; }
}
for m in qwen4 glimmer; do python3 tools/synthetic_model.py "$m" "$tmp/$m"; done
run "$tmp/qwen4"
run "$tmp/qwen4" --kv 8
run "$tmp/glimmer"
echo "purge check passed"
