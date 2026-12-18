#!/bin/bash
# Run a whole block of rows under ONE exclusive hold of every GPU lock (nested lockf -k, GPU_LOCKS as in locks.inc), so
# no other job can take the GPU between the block's rows; the rows themselves take no lock (LOCKS_HELD=1) but still go
# through tools/rowguard.py (GPU idle before each start, contention by process id, lock held until each row's tree has
# exited). Added 2026-12-17 for the M5 Max 2K competitor block, whose first mometal-default try overlapped another
# job's rows.
# usage: block.sh DRIVER [steps...]   e.g. HOSTKIND=m5max W=<work dir> OUT_NAME=COMP-X BLOCK_LEN=2048 \
#        tools/bench/block.sh tools/bench/comp_driver.sh block
set -euo pipefail
source "$(dirname "$0")/locks.inc"
exec ${LOCKS[@]+"${LOCKS[@]}"} env LOCKS_HELD=1 "$@"
