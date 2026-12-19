# How every driver here queues its GPU work (tools/gpu_queue.inc, rules in tools/gpu_queue.py): through
# a GPU job queue's `--bench` when one is installed, else `lockf -k` of each lock file in GPU_LOCKS,
# space-separated [~/.cache/gpu.lock] (-k keeps the file, so waiters never split onto two inodes). On a machine where
# an older tool still takes its own lock file, list the shared lock first and the old one after it, so a row holds
# both (docs/benchmark-method.md, "One GPU lock per Mac"). LOCKS is the prefix for the driver's own jobs (builds,
# servers, phases); rowlib.inc queues each row on its own (gpu_queue LABEL). GPU_QUEUE_MODE says which was used.
source "$(dirname "${BASH_SOURCE[0]}")/../gpu_queue.inc"
GPU_QUEUE_LOCKS=()
for _l in ${GPU_LOCKS:-$HOME/.cache/gpu.lock}; do GPU_QUEUE_LOCKS+=("$_l"); done
gpu_queue "$(basename "$0" .sh)"
LOCKS=("${GPU_QUEUE[@]}")
