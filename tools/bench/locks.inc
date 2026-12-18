# GPU lock files every driver here takes around GPU work (lockf -k, so the file is kept and waiters never split onto
# two inodes): GPU_LOCKS, space-separated [~/.cache/gpu.lock]. On a machine where an older tool still takes its own
# lock file, list the shared lock first and the old one after it, so a row holds both (docs/benchmark-method.md,
# "One GPU lock per Mac"). The 2026-12-17 runs held two such files on every machine.
LOCKS=()
for _l in ${GPU_LOCKS:-$HOME/.cache/gpu.lock}; do
  mkdir -p "$(dirname "$_l")" && touch "$_l" && LOCKS+=(lockf -k "$_l")
done
