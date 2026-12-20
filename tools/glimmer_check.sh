#!/bin/bash
# Muse Glimmer exactness check against the transformers reference (tools/glimmer_ref.py), for one prompt:
#   1. eryth greedy, 128 tokens (GEN), with the top-20 logits of every step (--dump-logits)
#   2. teacher-forced through the reference: agreement, identical prefix, logprob gaps, |dlogprob| (tf)
#   3. eryth's prefill with H dumped around the given layers, each half recomputed by the reference (layers)
# Usage: tools/glimmer_check.sh MODEL_DIR IDS_FILE OUT_DIR [LAYERS] [PY]
#   LAYERS: comma-separated layer indices for step 3 (default: every layer); PY: a Python with torch and
#   transformers >= 5.27.1 (default python3). GPU work runs under $GPU_LOCK (lockf) when that is set.
#   DRAFT_ARGS (for example "--dflash DIR --df 15 --fast-verify 1"): step 1 decodes drafted with those flags, without
#   logits (drafting refuses --dump-logits), so tf.json has agreement and logprob gaps only; step 3 is skipped
#   (prefill does not draft).
# Writes OUT_DIR/{manifest.json, tokens.txt, logits.jsonl, eryth.jsonl, tf.json, layers.json}; the layer dump is
# deleted after use. manifest.json (tools/glimmer_manifest.py): host, eryth commit ($ERYTH_COMMIT, else git HEAD),
# prompt and model shard SHA-256s.
set -euo pipefail
M=${1:?model dir}; IDS=${2:?ids file}; OUT=${3:?out dir}; LAYERS=${4:-}; PY=${5:-python3}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
E=$ROOT/build/eryth
mkdir -p "$OUT"
run() { if [ -n "${GPU_LOCK:-}" ]; then lockf -k "$GPU_LOCK" "$@"; else "$@"; fi; }
if [ -z "$LAYERS" ]; then
  n=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['text_config']['num_hidden_layers'])" "$M/config.json")
  LAYERS=$(seq -s, 0 $((n - 1)))
fi
COMMIT=${ERYTH_COMMIT:-$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)}
"$PY" "$ROOT/tools/glimmer_manifest.py" "$M" "$IDS" "$COMMIT" > "$OUT/manifest.json"
if [ -n "${DRAFT_ARGS:-}" ]; then
  # shellcheck disable=SC2086
  run "$E" --model "$M" --ids "$IDS" --gen "${GEN:-128}" --out "$OUT/tokens.txt" $DRAFT_ARGS --results "$OUT/eryth.jsonl" > /dev/null
  run "$PY" "$ROOT/tools/glimmer_ref.py" tf --model "$M" --ids "$IDS" --tokens "$OUT/tokens.txt" > "$OUT/tf.json"
  cat "$OUT/tf.json"
  exit 0
fi
run "$E" --model "$M" --ids "$IDS" --gen "${GEN:-128}" --out "$OUT/tokens.txt" --dump-logits "$OUT/logits.jsonl" \
  --results "$OUT/eryth.jsonl" > /dev/null
run "$PY" "$ROOT/tools/glimmer_ref.py" tf --model "$M" --ids "$IDS" --tokens "$OUT/tokens.txt" \
  --logits "$OUT/logits.jsonl" > "$OUT/tf.json"
run "$E" --model "$M" --ids "$IDS" --gen 1 --dump-layers "$OUT/layers.bin" --dump-at "$LAYERS" > /dev/null
run "$PY" "$ROOT/tools/glimmer_ref.py" layers --model "$M" --dump "$OUT/layers.bin" > "$OUT/layers.json"
rm -f "$OUT/layers.bin" "$OUT/layers.bin.json"
cat "$OUT/tf.json"
"$PY" - "$OUT/layers.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
for half in ("attn_half", "mlp_half"):
    m = [l[half]["mean"] for l in d["layers"]]
    x = [l[half]["max"] for l in d["layers"]]
    print(f"{half}: {len(m)} layers, per-token relative L2 mean of means {sum(m) / len(m):.2e}, "
          f"worst layer mean {max(m):.2e}, worst token {max(x):.2e}")
EOF
