#!/usr/bin/env bash
# Set up and run the server tests: ./.venv (tokenizers, for the mock engine) and the models' small text files (chat
# template, tokenizer, configs; no weights): Qwen4's (~13 MB) in .scratch/model, pinned to the snapshot ref.json was
# made from, and Muse Glimmer's (~28 MB) in .scratch/glimmer, pinned to the snapshot ref_glimmer.json was made from. Then the tests drive the eryth binary (ERYTH_BIN, default ../build/eryth from ../build.sh) against
# mock_engine.py, a fake engine: no GPU, no weights.
#   ./setup.sh            # venv + model files + tests
#   ./setup.sh --no-test
set -euo pipefail
cd "$(dirname "$0")"
REPO=mlx-community/Qwen4-35B-A3B-4bit
REV=8f55c0174eea7d6ee46ccaefdc1b59b219800209
[ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python --require-hashes -r requirements.txt
GLIMMER_REPO=meta-models/Muse-Glimmer-1.5-30B-INT4
GLIMMER_REV=a40eef960bfbb0afd41ced4ba1fc168f46d968bf
# fetch DIR REPO REV HASHES: the files HASHES lists, from REPO at REV, into DIR, checked against HASHES
fetch() {
  mkdir -p "$1"
  for f in $(awk '{print $2}' "$4"); do
    [ -s "$1/$f" ] || curl -fsSL -o "$1/$f" "https://huggingface.co/$2/resolve/$3/$f"
  done
  (cd "$1" && shasum -a 256 -c --quiet "$OLDPWD/$4") ||
    { echo "setup.sh: $1 does not hold the expected files; delete it and run this again" >&2; exit 1; }
}
fetch .scratch/model "$REPO" "$REV" model-files.sha256
fetch .scratch/glimmer "$GLIMMER_REPO" "$GLIMMER_REV" model-files-glimmer.sha256
[ "${1:-}" = "--no-test" ] && exit 0
cd tests
../.venv/bin/python -m unittest -q test_template test_parse test_server test_stream test_engine_cli test_harden test_drafters test_glimmer test_report test_vision test_speech test_secure test_sdist
