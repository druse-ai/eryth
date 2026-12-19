#!/bin/bash
# Run a whole block of rows as ONE GPU job (one job of a GPU job queue, or one nested `lockf -k` hold of every GPU lock;
# tools/bench/locks.inc), so no other job can take the GPU between the block's rows; the rows themselves queue for
# nothing (LOCKS_HELD=1, or inside the queue's job) but still go through tools/rowguard.py (GPU idle
# before each start, contention by process id, lock held until each row's tree has exited). Under the queue each
# row's rowguard reads its own window of the block's contention record.
# usage: block.sh DRIVER [steps...]   e.g. HOSTKIND=m5max W=<work dir> OUT_NAME=COMP-X BLOCK_LEN=2048 \
#        tools/bench/block.sh tools/bench/comp_driver.sh block
set -euo pipefail
source "$(dirname "$0")/locks.inc"
gpu_queue "block-$(basename "$1" .sh)"
exec "${GPU_QUEUE[@]}" env LOCKS_HELD=1 "$@"
