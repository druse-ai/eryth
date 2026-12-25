#!/usr/bin/env python3
"""How a GPU job on this Mac waits for its turn: the one place the bench scripts decide it (docs/benchmark-method.md,
"One GPU lock per Mac").

  gpu_queue.py prefix NAME [LOCK...]   first line: the mode; then the command prefix, one argument per line
  gpu_queue.inc                        the shell side: `gpu_queue NAME` sets GPU_QUEUE=(...) and GPU_QUEUE_MODE

Modes, first match wins:
- inside a job of a GPU job queue (P_JOB_ID and P_JOB_RECORD set; tools/job_record.py): that job already holds
  ~/.cache/gpu.lock, so the prefix takes no lock (a `lockf` on it would wait for itself forever). The mode is the
  one the job was queued with (GPU_QUEUE_MODE, set by the outer prefix), else "queue job".
- LOCKS_HELD=1: the caller holds the locks for a whole block (tools/bench/block.sh). No lock; the mode is the
  caller's GPU_QUEUE_MODE.
- no LOCK given: no lock at all, mode "none".
- a GPU job queue is installed: GPU_QUEUE_CMD, or the first line of ~/.cache/gpu.queue (written by the queue's
  installer), names an executable whose --help names --bench. Prefix `QUEUE --bench --name NAME --`: the queue
  waits for a quiet machine, holds the GPU locks it is configured with and writes the job's contention record,
  which rowguard.py reads. Lock files that are a separate file from ~/.cache/gpu.lock are not taken (the queue may
  hold them, and a second holder would wait forever): configure the queue with them, or better hard-link them to
  ~/.cache/gpu.lock. Mode "<queue command name> --bench".
- otherwise `lockf -k LOCK` for every LOCK, outermost first (-k keeps the file: plain lockf deletes it on exit and the
  next locker locks a different inode). Mode "lockf".
Every prefix ends with `env GPU_QUEUE_MODE=<mode>`, so the job (rowguard.py, bench.sh) records how it was queued.
"""
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import job_record  # noqa: E402

CANONICAL = os.path.expanduser("~/.cache/gpu.lock")
QUEUE_FILE = os.path.expanduser("~/.cache/gpu.queue")
_probe = {}


def queue_cmd(env=None):
    """Path of the installed GPU job queue command when it supports --bench, else None. Probed once per process:
    `QUEUE --help` or `QUEUE run --help` must name --bench (without it the queue has no quiet-machine wait and no
    contention record)."""
    env = os.environ if env is None else env
    cand = env.get("GPU_QUEUE_CMD")
    if not cand:
        try:
            with open(QUEUE_FILE) as fh:
                cand = fh.readline().strip()
        except OSError:
            cand = None
    if not cand:
        return None
    if cand in _probe:
        return _probe[cand]
    path = cand if os.sep in cand else shutil.which(cand, path=env.get("PATH"))
    found = None
    if path and os.path.isfile(path) and os.access(path, os.X_OK):
        for args in (["--help"], ["run", "--help"]):
            try:
                r = subprocess.run([path] + args, capture_output=True, text=True, timeout=10)
                if "--bench" in (r.stdout or "") + (r.stderr or ""):
                    found = path
                    break
            except (OSError, subprocess.SubprocessError):
                pass
    _probe[cand] = found
    return found


def _same_file(a, b):
    try:
        sa, sb = os.stat(a), os.stat(b)
    except OSError:
        return os.path.abspath(a) == os.path.abspath(b)
    return (sa.st_dev, sa.st_ino) == (sb.st_dev, sb.st_ino)


def prefix(name, locks, env=None):
    """(mode, argv prefix, notes) for one GPU job called NAME, given the lock files LOCK... (outermost first)."""
    env = os.environ if env is None else env
    locks = [os.path.expanduser(x) for x in locks if x]
    notes, pre = [], []
    if job_record.job_env(env):
        mode = env.get("GPU_QUEUE_MODE") or "queue job"
    elif env.get("LOCKS_HELD") == "1":
        mode = env.get("GPU_QUEUE_MODE") or "lockf"
    elif not locks:
        mode = "none"
    elif queue_cmd(env):
        q = queue_cmd(env)
        mode, pre = os.path.basename(q) + " --bench", [q, "--bench", "--name", name[:48], "--"]
        other = [x for x in locks if not _same_file(x, CANONICAL)]
        if other:
            notes.append("not taken under the job queue (separate files from %s; configure the queue with them or "
                         "hard-link them): %s" % (CANONICAL, " ".join(other)))
    else:
        mode = "lockf"
        for lk in locks:
            d = os.path.dirname(lk)
            if d:
                os.makedirs(d, exist_ok=True)
            open(lk, "a").close()
            pre += ["lockf", "-k", lk]
    return mode, pre + ["env", "GPU_QUEUE_MODE=" + mode], notes


def main():
    if len(sys.argv) < 3 or sys.argv[1] != "prefix":
        sys.exit("usage: gpu_queue.py prefix NAME [LOCK...]")
    mode, pre, notes = prefix(sys.argv[2], sys.argv[3:])
    for n in notes:
        print("gpu_queue: " + n, file=sys.stderr)
    if any("\n" in a for a in pre):
        sys.exit("gpu_queue: a lock path holds a newline")
    print("\n".join([mode] + pre))


if __name__ == "__main__":
    main()
