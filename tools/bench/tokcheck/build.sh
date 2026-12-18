#!/bin/bash
# Build tokcheck against one engine's source tree (CPU only, no Metal): build.sh ENGINE_SRC_DIR OUT_BIN
set -euo pipefail
SRC=$1 OUT=$2; HERE=$(cd "$(dirname "$0")" && pwd)
clang++ -std=c++20 -O2 -I"$SRC" -I"$SRC/core" -I"$SRC/text" "$HERE/tokcheck.cpp" "$SRC/text/tokenizer.cpp" \
  $([[ -f $SRC/core/gguf.cpp ]] && echo "$SRC/core/gguf.cpp") -o "$OUT" -framework Foundation
