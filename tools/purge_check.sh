#!/bin/bash
# What `eryth serve --private` leaves in memory after a purge, on models of random weights (tools/synthetic_model.py):
# searches the process's memory and its GPU buffers for the chats, with images and every drafter. Needs a GPU, 400 MB of
# disk and about a minute.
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
run "$tmp/qwen4" --kv 8 --dflash "$tmp/qwen4/dflash"
QW_FASTVP=1 run "$tmp/qwen4" --dflash "$tmp/qwen4/dflash"  # drafts checked by the batched pass and head
# with a margin the drafts decide the tokens: a snapshot kept through a purge must still hold the drafter's context
run "$tmp/qwen4" --dflash "$tmp/qwen4/dflash" --fast-accept 2
run "$tmp/glimmer"
run "$tmp/glimmer" --dflash "$tmp/glimmer/dflash"
# a server that is killed while the engine streams: the engine stops by itself and purges on its way out, instead of
# dying of the broken pipe
for m in qwen4 glimmer; do
  echo "== $m: the server is killed during a reply"
  python3 - "$bin" "$tmp/$m" 2> "$tmp/log" <<'EOF' || { tail -20 "$tmp/log" >&2; exit 1; }
import json, subprocess, sys, time
p = subprocess.Popen([sys.argv[1], "serve", "--model", sys.argv[2], "--ctx", "32768", "--exact-plain", "--preset", "none",
                      "--private"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
def send(**c):
    p.stdin.write(json.dumps(c).encode() + b"\n")
    p.stdin.flush()
send(cmd="prefill", ids=list(range(10000, 10500)))
assert json.loads(p.stdout.readline())["ok"]
send(cmd="generate", max_tokens=30000, stop_ids=[], stream=True, draft="none")
assert json.loads(p.stdout.readline())["event"] == "token"
t = time.monotonic()
p.stdout.close()
p.stdin.close()
code = p.wait(60)
print(f"{'ok  ' if code == 0 else 'FAIL'} exit code {code} after {time.monotonic() - t:.2f} s")
sys.exit(code != 0)
EOF
done
echo "purge check passed"
