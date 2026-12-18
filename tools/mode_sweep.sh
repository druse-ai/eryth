#!/usr/bin/env bash
# Runs eryth in each drafting mode on one prompt and prints a table for a bug report:
# exact-plain, the default, --mtp 1/2/3. Greedy, 128 tokens, 3 rounds interleaved.
# usage: tools/mode_sweep.sh [MODEL_DIR] [IDS_FILE]
#   MODEL_DIR defaults to the newest Qwen4-35B-A3B 4-bit snapshot in the Hugging Face cache.
#   IDS_FILE (token ids, one line, space separated) is made from a fixed coding prompt when omitted.
# The output is meant to be pasted into a public issue: it names no hostname, user or home path.
set -euo pipefail

# Shorten the home dir to ~ and hide any other /Users/<name> in a line that will be printed.
scrub() { local l=${1//"$HOME"/\~}; printf '%s' "$l" | sed -E 's#/Users/[^/ ]+#/Users/<user>#g'; }

command -v eryth >/dev/null || { echo "eryth is not on PATH"; exit 1; }
M=${1:-$(ls -dt ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ 2>/dev/null | head -1 || true)}
[ -d "$M" ] || { echo "no Qwen4-35B-A3B 4-bit snapshot in the HF cache; pass the model dir as the first argument"; exit 1; }
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
IDS=${2:-}
if [ -z "$IDS" ]; then
  IDS=$W/ids.txt
  cat > "$W/mk.py" <<'EOF'
import sys
from tokenizers import Tokenizer
m, out = sys.argv[1], sys.argv[2]
ask = ("Write a Python module that parses a CSV file of orders (id, customer, amount, date), "
       "validates every row, groups totals by customer and month, and prints a report. "
       "Include type hints, docstrings and unit tests.")
# The chat template with thinking on, as tools/mkids.py builds it.
text = "<|im_start|>user\n" + ask + "<|im_end|>\n<|im_start|>assistant\n<think>\n"
tok = Tokenizer.from_file(m + "/tokenizer.json")
tok = tok if hasattr(tok, "encode") else tok.compile()  # tokenizers 1.x encodes with compile()
ids = tok.encode(text).ids
open(out, "w").write(" ".join(map(str, ids)) + "\n")
EOF
  # mk.py works with tokenizers 0.x and 1.x (tools/test_tokenizers.py checks the same shim in the other tools).
  if python3 -c "import tokenizers" 2>/dev/null; then
    python3 "$W/mk.py" "$M" "$IDS"
  elif command -v uv >/dev/null; then uv run -q --no-project --with "tokenizers>=0.21,<2" python "$W/mk.py" "$M" "$IDS"
  else echo "needs the Python tokenizers package: python3 -m pip install --user tokenizers (or install uv)"; exit 1; fi
fi

echo "eryth: $(eryth --version 2>&1 | head -1)"
# The chip name alone is not a machine: the same chip ships with different CPU and GPU core counts.
gpu=$(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Total Number of Cores/{print $2; exit}')
pc=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo ?); ec=$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo ?)
echo "machine: $(sysctl -n hw.model), $(sysctl -n machdep.cpu.brand_string), CPU ${pc}P+${ec}E, GPU ${gpu:-?} cores, $(($(sysctl -n hw.memsize) / 1073741824)) GB, macOS $(sw_vers -productVersion)"
wl=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0); [ "$wl" = 0 ] && wl="default" || wl="$wl MB"
echo "wired limit: $wl, power: $(pmset -g batt 2>/dev/null | grep -o "'.*'" | tr -d "'" || echo ?), thermal: $(pmset -g therm 2>/dev/null | grep -o 'CPU_Speed_Limit.*' || echo n/a)"
md=${M%/}
case "$md" in
  */models--*/snapshots/*) echo "model: $(basename "$(dirname "$(dirname "$md")")" | sed 's/^models--//; s/--/\//') (snapshot $(basename "$md" | cut -c1-12))";;
  *) echo "model: $(basename "$md") (local dir)";;
esac
echo

# eryth <= 0.2.3 finds the MTP head by itself for the default but needs --mtp-weights for an explicit --mtp K,
# so ask eryth where it finds the head (its own lookup) and pass that.
MTPW=$(eryth drafters --model "$M" --list 2>/dev/null | sed -n 's/^mtp: //p' || true)
[ "$MTPW" = none ] && MTPW=""
DFL=$(eryth drafters --model "$M" --list 2>/dev/null | sed -n 's/^dflash: //p' || true)
echo "drafters: MTP head $([ -n "$MTPW" ] && echo found || echo none), DFlash $([ -n "$DFL" ] && [ "$DFL" != none ] && echo found || echo none)"

MODES=("--exact-plain" "default" "--mtp 1" "--mtp 2" "--mtp 3")
tagof() { echo "$1" | tr -d ' -'; }
for round in 1 2 3; do
  for mode in "${MODES[@]}"; do
    args=()
    case "$mode" in
      default) ;;
      --mtp*) args=(--mtp "${mode#--mtp }"); [ -n "$MTPW" ] && args+=(--mtp-weights "$MTPW");;
      *) args=("$mode");;
    esac
    tag=$(tagof "$mode"); log=$W/$tag-$round.log
    eryth --model "$M" --ids "$IDS" --gen 128 ${args[@]+"${args[@]}"} --out "$W/$tag-$round.tok" > /dev/null 2> "$log" && rc=0 || rc=$?
    # Only eryth's own stderr lines: its stdout result row names the machine.
    line=$(grep -h '^\[eryth\] decode ' "$log" | tail -1 || true)
    if [ -z "$line" ]; then line="FAILED (exit $rc): $(grep -v '^\[eryth\] *drafts:\|ctx:' "$log" | tail -2 | tr '\n' ' ')"; fi
    printf '%-14s round %d  %s\n' "$mode" "$round" "$(scrub "$line")"
    # Round 1 also shows the drafter, preset and tune lines.
    if [ "$round" = 1 ]; then
      grep -h -E '^\[eryth\] (preset |dflash drafter|tune: )' "$log" | while IFS= read -r l; do printf '                 %s\n' "$(scrub "$l")"; done || true
    fi
    [ "$round$mode" = "3--mtp 3" ] || sleep 10
  done
done

echo
echo "tokens identical to --exact-plain, per round (DIFFERENT is a bug only when that mode's preset line says"
echo "its greedy output equals plain decoding):"
for mode in "${MODES[@]:1}"; do
  tag=$(tagof "$mode"); out=""
  for round in 1 2 3; do
    a=$W/exactplain-$round.tok; b=$W/$tag-$round.tok
    if [ ! -s "$a" ] || [ ! -s "$b" ]; then r="n/a(run failed)"
    elif cmp -s "$a" "$b"; then r=same; else r=DIFFERENT; fi
    out="$out $r"
  done
  printf '  %-10s%s\n' "$mode" "$out"
done
n=n/a; [ -s "$W/exactplain-1.tok" ] && n=$(wc -l < "$W/exactplain-1.tok" | tr -d ' ')
echo "tokens per run (128 unless the model stopped early): $n"
