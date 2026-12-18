#!/usr/bin/env bash
# Runs eryth in each drafting mode on one prompt and prints a table for a bug report:
# exact-plain, the default, --mtp 1/2/3. Greedy, 128 tokens, 3 rounds interleaved.
# usage: tools/mode_sweep.sh [MODEL_DIR] [IDS_FILE]
#   MODEL_DIR defaults to the newest Qwen4-35B-A3B 4-bit snapshot in the Hugging Face cache.
#   IDS_FILE (token ids, one line, space separated) is made from a fixed coding prompt when omitted.
set -euo pipefail

M=${1:-$(ls -dt ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ 2>/dev/null | head -1)}
[ -d "$M" ] || { echo "model dir not found; pass it as the first argument"; exit 1; }
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
IDS=${2:-}
if [ -z "$IDS" ]; then
  IDS=$W/ids.txt
  python3 - "$M" "$IDS" <<'EOF'
import sys
m, out = sys.argv[1], sys.argv[2]
text = ("Write a Python module that parses a CSV file of orders (id, customer, amount, date), "
        "validates every row, groups totals by customer and month, and prints a report. "
        "Include type hints, docstrings and unit tests.")
try:
    from tokenizers import Tokenizer
    ids = Tokenizer.from_file(m + "/tokenizer.json").encode(text).ids
except ImportError:
    from transformers import AutoTokenizer
    ids = AutoTokenizer.from_pretrained(m).encode(text)
open(out, "w").write(" ".join(map(str, ids)) + "\n")
EOF
fi

echo "eryth: $(eryth --version 2>&1 | head -1)"
echo "chip: $(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) / 1073741824)) GB, macOS $(sw_vers -productVersion)"
echo "wired limit: $(sysctl -n iogpu.wired_limit_mb 2>/dev/null) MB, thermal: $(pmset -g therm 2>/dev/null | grep -o 'CPU_Speed_Limit.*' || echo n/a)"
echo "model: $M"
echo

MODES=("--exact-plain" "default" "--mtp 1" "--mtp 2" "--mtp 3")
for round in 1 2 3; do
  for mode in "${MODES[@]}"; do
    flag=$mode; [ "$mode" = default ] && flag=""
    tag=$(echo "$mode" | tr -d ' -')
    # shellcheck disable=SC2086
    eryth --model "$M" --ids "$IDS" --gen 128 $flag --out "$W/$tag-$round.tok" > "$W/$tag-$round.log" 2>&1 || true
    line=$(grep -E -i "decode|tok/s|accept" "$W/$tag-$round.log" | tail -2 | tr '\n' ' ')
    printf '%-14s round %d  %s\n' "$mode" "$round" "$line"
    sleep 10
  done
done

echo
echo "tokens identical to --exact-plain (round 1):"
for mode in "${MODES[@]:1}"; do
  tag=$(echo "$mode" | tr -d ' -')
  cmp -s "$W/exactplain-1.tok" "$W/$tag-1.tok" && r=same || r=DIFFERENT
  printf '  %-10s %s\n' "$mode" "$r"
done
