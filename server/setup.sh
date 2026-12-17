#!/usr/bin/env bash
# Set up the server tests: ./.venv (jinja2, tokenizers: the Python reference server and the mock engine) and the
# model's small text files (chat template, tokenizer, configs; ~13 MB, no weights) in .scratch/model, pinned to the
# snapshot ref.json was made from. Then runs the tests against the mock engine: the Python server, and the Rust
# server in ../build/eryth when it is built (../build.sh).
#   ./setup.sh            # venv + model files + tests
#   ./setup.sh --no-test
set -euo pipefail
cd "$(dirname "$0")"
REPO=mlx-community/Qwen4-35B-A3B-4bit
REV=8f55c0174eea7d6ee46ccaefdc1b59b219800209
[ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python -r requirements.txt
mkdir -p .scratch/model
for f in chat_template.jinja tokenizer.json tokenizer_config.json generation_config.json config.json; do
  [ -s ".scratch/model/$f" ] || curl -fsSL -o ".scratch/model/$f" "https://huggingface.co/$REPO/resolve/$REV/$f"
done
[ "${1:-}" = "--no-test" ] && exit 0
cd tests
SUITES=(test_template test_parse test_server test_stream)
../.venv/bin/python -m unittest -q "${SUITES[@]}"
if [ -x ../../build/eryth ] && ../../build/eryth --version >/dev/null 2>&1; then
  echo "== the same tests against the Rust server (build/eryth)"
  ERYTH_RUST="$(cd ../.. && pwd)/build/eryth" ../.venv/bin/python -m unittest -q "${SUITES[@]}"
fi
