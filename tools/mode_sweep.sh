#!/usr/bin/env bash
# Runs eryth in each drafting mode on one prompt and prints a table for a bug report:
# exact-plain, the default, --mtp 1/2/3. Greedy, 128 tokens, 3 rounds interleaved.
# usage: tools/mode_sweep.sh [MODEL_DIR] [IDS_FILE]
#   MODEL_DIR defaults to the newest Qwen4-35B-A3B 4-bit snapshot in the Hugging Face cache.
#   IDS_FILE (token ids, one line, space separated) is made from a fixed coding prompt when omitted.
# The output is meant to be pasted into a public issue: it names no hostname, user or home path.
set -euo pipefail

command -v eryth >/dev/null || { echo "eryth is not on PATH"; exit 1; }
M=${1:-$(ls -dt ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ 2>/dev/null | head -1)}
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
ids = Tokenizer.from_file(m + "/tokenizer.json").encode(text).ids
open(out, "w").write(" ".join(map(str, ids)) + "\n")
EOF
  # tokenizers 1.0 dropped Tokenizer.encode, so use a 0.x release.
  if python3 -c "import tokenizers; assert hasattr(tokenizers.Tokenizer, 'encode')" 2>/dev/null; then
    python3 "$W/mk.py" "$M" "$IDS"
  elif command -v uv >/dev/null; then uv run -q --with "tokenizers<1" python "$W/mk.py" "$M" "$IDS"
  else echo "needs tokenizers 0.x: python3 -m pip install --user 'tokenizers<1' (or install uv)"; exit 1; fi
fi

echo "eryth: $(eryth --version 2>&1 | head -1)"
# The chip name alone is not a machine: the same chip ships with different CPU and GPU core counts.
gpu=$(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Total Number of Cores/{print $2; exit}')
pc=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo ?); ec=$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo ?)
echo "machine: $(sysctl -n hw.model), $(sysctl -n machdep.cpu.brand_string), CPU ${pc}P+${ec}E, GPU ${gpu:-?} cores, $(($(sysctl -n hw.memsize) / 1073741824)) GB, macOS $(sw_vers -productVersion)"
wl=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0); [ "$wl" = 0 ] && wl="default" || wl="$wl MB"
echo "wired limit: $wl, power: $(pmset -g batt 2>/dev/null | grep -o "'.*'" | tr -d "'" || echo ?), thermal: $(pmset -g therm 2>/dev/null | grep -o 'CPU_Speed_Limit.*' || echo n/a)"
md=${M%/}
echo "model: $(basename "$(dirname "$(dirname "$md")")" | sed 's/^models--//; s/--/\//') (snapshot $(basename "$md" | cut -c1-12))"
echo

# eryth <= 0.2.3 finds the MTP head by itself for the default but needs --mtp-weights for an explicit --mtp K.
bits=$(grep -o '"bits": *[0-9]*' "$M/config.json" 2>/dev/null | head -1 | grep -o '[0-9]*$' || true)
MTPW=$(find "$M" "${ERYTH_CACHE:-$HOME/.cache/eryth}" -name "*mtp*${bits:-4}bit*.safetensors" 2>/dev/null | head -1 || true)
[ -n "$MTPW" ] && echo "MTP head: found" || echo "MTP head: not found (run: eryth drafters --model DIR)"

MODES=("--exact-plain" "default" "--mtp 1" "--mtp 2" "--mtp 3")
tagof() { echo "$1" | tr -d ' -'; }
for round in 1 2 3; do
  for mode in "${MODES[@]}"; do
    flag=$mode; [ "$mode" = default ] && flag=""
    case "$mode" in --mtp*) [ -n "$MTPW" ] && flag="$flag --mtp-weights $MTPW";; esac
    tag=$(tagof "$mode"); log=$W/$tag-$round.log
    # shellcheck disable=SC2086
    eryth --model "$M" --ids "$IDS" --gen 128 $flag --out "$W/$tag-$round.tok" > /dev/null 2> "$log" && rc=0 || rc=$?
    # Only eryth's own stderr lines: its stdout result row names the machine.
    line=$(grep -h '^\[eryth\] decode ' "$log" | tail -1 || true)
    if [ -z "$line" ]; then line="FAILED (exit $rc): $(grep -v '^\[eryth\] *drafts:\|ctx:' "$log" | tail -2 | tr '\n' ' ')"; fi
    printf '%-14s round %d  %s\n' "$mode" "$round" "$line"
    # Round 1 also shows the drafter, preset and tune lines, with the home dir shortened to ~.
    if [ "$round" = 1 ]; then
      grep -h -E '^\[eryth\] (preset |MTP head|dflash drafter|tune: )' "$log" | sed "s#$HOME#~#g; s/^/                 /" || true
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
echo "tokens per run (128 unless the model stopped early): $(wc -l < "$W/exactplain-1.tok" 2>/dev/null | tr -d ' ' || echo n/a)"
