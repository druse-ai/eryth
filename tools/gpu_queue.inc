# gpu_queue NAME [LOCK...]: GPU_QUEUE=(command prefix of one GPU job) and GPU_QUEUE_MODE (<queue> --bench, lockf,
# none, ...), decided by tools/gpu_queue.py (its docstring has the rules). Run a job as "${GPU_QUEUE[@]}" CMD...
# With no LOCK the lock files are GPU_QUEUE_LOCKS (set by the caller, e.g. tools/bench/locks.inc). Exits the
# script when the helper fails: a job never runs without the queue or lock it asked for.
_GQ_PY=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gpu_queue.py
gpu_queue() {
  local name=$1 line out; shift
  (( $# )) || set -- ${GPU_QUEUE_LOCKS[@]+"${GPU_QUEUE_LOCKS[@]}"}
  out=$(python3 "$_GQ_PY" prefix "$name" "$@") || { echo "gpu_queue: tools/gpu_queue.py failed" >&2; exit 1; }
  GPU_QUEUE=(); GPU_QUEUE_MODE=
  while IFS= read -r line; do
    if [[ -z $GPU_QUEUE_MODE ]]; then GPU_QUEUE_MODE=$line; else GPU_QUEUE+=("$line"); fi
  done <<< "$out"
}
