#!/bin/bash
# CI: the native checks that need no GPU. Run ./build.sh first (it builds build/eryth and the server's static
# library). This script then
#   - checks that build/eryth reports the package version and stops with its usage before any GPU work;
#   - builds the engine again with -Wall -Wextra -Werror, AddressSanitizer and UndefinedBehaviorSanitizer
#     (build/eryth-asan), and runs its CPU-only paths: selftest-spec (speculative sampling against plain sampling),
#     selftest-vision (image messages) and argument errors;
#   - runs the server tests (server/tests, every test_*.py) against build/eryth-asan with server/mock_engine.py as
#     the engine: no GPU, no weights. server/setup.sh fetches the tokenizer and template files (~13 MB);
#   - runs tools/test_tokenizers.py: the tools that use the Python `tokenizers` package, under 0.x and 1.x (each
#     installed with hashes), on a made-up tokenizer and on the real one server/setup.sh fetched.
# GPU tests and the exactness checks on real weights run on our own Macs before a release (AGENTS.md).
#   tools/ci/native.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
lib=server-rs/target/release/liberyth_server.a
for f in build/eryth build/kernels_src.h "$lib"; do
  [ -e "$f" ] || { echo "native.sh: $f missing; run ./build.sh first" >&2; exit 1; }
done

step() { echo "== $*"; }

# usage: expect_exit CODE PATTERN CMD...: CMD exits CODE and its output has a line matching PATTERN
expect_exit() {
  local want=$1 pat=$2 out rc
  shift 2
  set +e; out=$("$@" 2>&1 </dev/null); rc=$?; set -e
  if [ "$rc" != "$want" ] || ! grep -q -- "$pat" <<<"$out"; then
    echo "$out"; echo "FAIL: '$*' exited $rc (want $want), output must match '$pat'" >&2; exit 1
  fi
}

step "release build: version, usage"
python3 tools/ci/check.py version --eryth-bin build/eryth
expect_exit 1 '^usage: eryth --model' build/eryth --gen 1

step "engine with -Wall -Wextra -Werror and ASan/UBSan"
clang++ -std=c++17 -O1 -g -fobjc-arc -Wall -Wextra -Werror -Wno-unused-function \
  -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
  -Ibuild src/*.mm "$lib" -mmacosx-version-min=15.0 \
  -framework Metal -framework Foundation -framework IOKit -o build/eryth-asan
export ASAN_OPTIONS=detect_leaks=0:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
bin=$PWD/build/eryth-asan

step "sanitized engine: CPU-only paths"
"$bin" selftest-spec
"$bin" selftest-breeze
"$bin" selftest-vision
expect_exit 1 '^usage: eryth --model' "$bin" --gen 1
expect_exit 1 'missing value for --model' "$bin" --model
expect_exit 1 '^usage: eryth drafters' "$bin" drafters
"$bin" --version | grep -qx "eryth $(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)"

step "server tests against the sanitized binary (mock engine)"
server/setup.sh --no-test
cd server/tests
ERYTH_BIN="$bin" ../.venv/bin/python -m unittest discover -q -p 'test_*.py'
cd ../..

step "tools with tokenizers 0.x and 1.x"
QWEN_TOKENIZER=require python3 tools/test_tokenizers.py
echo "native checks passed"
