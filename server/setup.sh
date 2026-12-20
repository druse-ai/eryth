#!/usr/bin/env bash
# Set up and run the server tests: ./.venv (tokenizers, for the mock engine) and the model's small text files (chat
# template, tokenizer, configs; ~13 MB, no weights) in .scratch/model, pinned to the snapshot ref.json was made
# from. Then the tests drive the eryth binary (ERYTH_BIN, default ../build/eryth from ../build.sh) against
# mock_engine.py, a fake engine: no GPU, no weights.
#   ./setup.sh            # venv + model files + tests
#   ./setup.sh --no-test
set -euo pipefail
cd "$(dirname "$0")"
REPO=mlx-community/Qwen4-35B-A3B-4bit
REV=8f55c0174eea7d6ee46ccaefdc1b59b219800209
[ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python --require-hashes -r requirements.txt
mkdir -p .scratch/model
for f in chat_template.jinja tokenizer.json tokenizer_config.json generation_config.json config.json; do
  [ -s ".scratch/model/$f" ] || curl -fsSL -o ".scratch/model/$f" "https://huggingface.co/$REPO/resolve/$REV/$f"
done
(cd .scratch/model && shasum -a 256 -c --quiet ../../model-files.sha256) ||
  { echo "setup.sh: .scratch/model does not hold the expected files; delete it and run this again" >&2; exit 1; }
[ "${1:-}" = "--no-test" ] && exit 0
cd tests
../.venv/bin/python -m unittest -q test_template test_parse test_server test_stream test_engine_cli test_harden test_drafters test_vision
