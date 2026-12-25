#!/usr/bin/env python3
"""Unit tests for tools/job_record.py (a GPU job queue's contention record over a row) and tools/gpu_queue.py (how a
GPU job is queued). No GPU, no queue install, no benchmark: records are fixtures written to a temporary directory and
the queue command is a fake script. Run by tools/test_rowguard.py (CI) or on its own:

  python3 tools/test_job_queue.py          (stdlib only)
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gpu_queue  # noqa: E402
import job_record as sr  # noqa: E402

T0 = 1766150000000   # ms; the fixtures' clock

# A record as the contract writes it (tools/job_record.py), samples filled in by record()
BASE = {
    "format": "example-job-record/1",
    "id": "42", "name": "row-16k", "who": "eryth", "machine": "studio", "command": "python3 tools/rowguard.py ...",
    "cwd": "/tmp", "classes": ["bench", "exclusive"], "bench": True, "queue_mode": "example-job --bench",
    "queued_ms": T0 - 60000, "started_ms": T0 - 30000, "ended_ms": None, "exit": None, "state": "running",
    "sample_ms": 1000,
    "quiet": {"asked": True, "reached": True, "waited_s": 12.3, "foreign_cpu_pct_of_core": 8.1, "thermal": "nominal",
              "load1": 1.2},
    "held": {"ci": "held out (exclusive)", "worker": "drained", "build_slots": [1, 2]},
    "services": [{"name": "stt", "pids": [123], "policy": "pause", "action": "paused", "gpu_gb": 8, "mem_gb": 12},
                 {"name": "tts", "pids": [124], "policy": "keep", "action": "kept", "gpu_gb": 2, "mem_gb": 3}],
    "own": {"root_pid": 999, "pids_seen": 12, "cpu_s": 345.1, "gpu_ms": 12000.0},
    "foreign": {"cpu_s": 3.2, "cpu_avg_pct_of_core": 1.1, "gpu_ms": 0.0, "disk_mb": 4.0, "pageins": 10,
                "processes": [{"pid": 77, "cmd": "searchpartyd", "cpu_s": 2.1, "avg_pct": 0.8, "gpu_ms": 0,
                               "disk_mb": 0.1, "pageins": 0, "footprint_mb_max": 30, "ancestor": False,
                               "service": None, "foreign": False}]},
    "mem_bw": {"measured": False, "why": "per-process memory bandwidth needs root (powermetrics/IOReport); proxies below",
               "swap_io_mb": 0.0, "foreign_pageins": 10},
    "samples": [],
    "thresholds": {"cpu_avg_pct": 5, "cpu_s_short": 3, "gpu_ms": 50, "disk_mb": 200},
    "contended": False, "contended_reasons": [],
    "probe_failures": [{"probe": "gpu_clients", "count": 1}],
    "some_future_field": {"ignored": True},
}


def sample(t_ms, cpu=0.5, gpu=0.0, disk=0.0, top=None, **extra):
    s = {"t_ms": t_ms, "dt_ms": 1000, "foreign_cpu_pct": cpu, "foreign_gpu_ms": gpu, "foreign_disk_mbs": disk,
         "own_cpu_pct": 980.0, "thermal": "nominal", "top": top if top is not None else [[77, cpu, gpu]]}
    s.update(extra)
    return s


def record(start_ms, end_ms, **kw):
    """A record with 1 s samples from start_ms to end_ms (t_ms = end of each interval); kw: sample() arguments."""
    r = copy.deepcopy(BASE)
    r["samples"] = [sample(t, **kw) for t in range(int(start_ms) + 1000, int(end_ms) + 1, 1000)]
    return r


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def time(self):
        return self.t

    def sleep(self, d):
        self.t += d


class RecordWindow(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="job-record-test-")
        self.path = os.path.join(self.d, "42.json")

    def tearDown(self):
        shutil.rmtree(self.d, True)

    def write(self, rec):
        with open(self.path, "w") as fh:
            fh.write(rec if isinstance(rec, str) else json.dumps(rec))

    def row(self, start=T0 + 10000, end=T0 + 40000, **kw):
        return sr.for_row(self.path, start, end, clock=FakeClock(), **kw)

    # a clean record: covered, not contended, the record's own fields kept
    def test_clean(self):
        self.write(record(T0, T0 + 45000))
        b = self.row(copy_to=os.path.join(self.d, "info.job-record"))
        self.assertNotIn("error", b)
        self.assertTrue(b["covered"])
        self.assertFalse(b["contended"])
        self.assertEqual(b["job_id"], "42")
        self.assertEqual(b["queue_mode"], "example-job --bench")
        self.assertEqual(b["services_paused"], ["stt"])
        self.assertEqual([s["name"] for s in b["services"]], ["stt", "tts"])
        self.assertEqual(b["mem_bw"]["measured"], False)
        self.assertEqual(b["window"]["samples"], 30)
        self.assertAlmostEqual(b["window"]["foreign_cpu_s"], 0.15)
        self.assertEqual(b["samples_source"], "record")
        with open(self.path, "rb") as fh, open(b["copy"][0], "rb") as cp:
            raw = cp.read()
            self.assertEqual(fh.read(), raw)                         # the record as read, byte for byte
        import hashlib
        self.assertEqual(b["sha256"], hashlib.sha256(raw).hexdigest())
        with open(b["copy"][1]) as fh:
            self.assertEqual(len(fh.read().splitlines()), 30)       # only the window's samples

    # a contended record: foreign CPU, GPU and disk each over the thresholds
    def test_contended_cpu(self):
        self.write(record(T0, T0 + 45000, cpu=40.0))
        b = self.row()
        self.assertTrue(b["contended"])
        self.assertIn("foreign CPU", b["window"]["contended_reasons"][0])
        self.assertEqual(b["window"]["top_cpu_s_gpu_ms"][0][:2], [77, "searchpartyd"])

    def test_idle_os_daemons_not_contended(self):
        # several idle daemons summing to >5 % of one core, each well under 5 %: not contended (per-process limit)
        r = record(T0, T0 + 45000, cpu=7.2, top=[[10, 1.8, 0.0], [11, 1.8, 0.0], [12, 1.8, 0.0], [13, 1.8, 0.0]])
        self.write(r)
        b = self.row()
        self.assertFalse(b["contended"], b["window"]["contended_reasons"])
        self.assertAlmostEqual(b["window"]["foreign_cpu_avg_pct"], 7.2, places=1)

    def test_contended_gpu_and_disk(self):
        self.write(record(T0, T0 + 45000, gpu=10.0, disk=10.0))
        b = self.row()
        self.assertTrue(b["contended"])
        why = " ".join(b["window"]["contended_reasons"])
        self.assertIn("GPU", why)
        self.assertIn("disk", why)

    def test_short_row_cpu_seconds(self):
        # the record's thresholds are used: average limit 50 %, so only the CPU-seconds rule of a short row fires
        # (20 % of a core for a 20 s row = 4 s > 3 s); the same load in a 70 s row is under both limits
        r = record(T0, T0 + 90000, cpu=20.0)
        r["thresholds"]["cpu_avg_pct"] = 50
        self.write(r)
        b = self.row(T0 + 10000, T0 + 30000)
        self.assertEqual(len(b["window"]["contended_reasons"]), 1)
        self.assertIn("under 60 s", b["window"]["contended_reasons"][0])
        self.assertEqual(b["window"]["thresholds"]["cpu_avg_pct"], 50.0)
        self.assertFalse(self.row(T0 + 10000, T0 + 80000)["contended"])

    def test_burst_outside_the_window_does_not_count(self):
        r = record(T0, T0 + 45000)
        for s in r["samples"]:
            if s["t_ms"] <= T0 + 9000 or s["t_ms"] - s["dt_ms"] >= T0 + 40000:
                s["foreign_cpu_pct"] = 800.0
        self.write(r)
        self.assertFalse(self.row()["contended"])

    def test_straddling_sample_counts_whole(self):
        r = record(T0, T0 + 45000)
        r["samples"][9]["foreign_gpu_ms"] = 400.0   # interval T0+9.0..T0+10.0 s; the row starts at T0+9.5 s
        self.write(r)
        self.assertTrue(self.row(T0 + 9500, T0 + 40000)["contended"])

    def test_probe_failure_in_a_sample(self):
        r = record(T0, T0 + 45000)
        r["samples"][20]["probe_failures"] = ["gpu_clients"]
        self.write(r)
        self.assertTrue(self.row()["contended"])

    # samples that stop before the row end: waits, then records the gap; not contended by itself
    def test_samples_stop_before_row_end(self):
        self.write(record(T0, T0 + 30000))
        clock = FakeClock()
        b = sr.for_row(self.path, T0 + 10000, T0 + 40000, clock=clock)
        self.assertFalse(b["covered"])
        self.assertFalse(b["contended"])
        self.assertIn("does not cover", b["error"])
        self.assertGreaterEqual(clock.t, sr.WAIT_S)     # it waited for the last sample before giving up

    def test_uncovered_but_contended_samples_still_count(self):
        self.write(record(T0, T0 + 30000, cpu=50.0))
        b = self.row()
        self.assertFalse(b["covered"])
        self.assertTrue(b["contended"])

    def test_gap_is_not_covered(self):
        r = record(T0, T0 + 45000)
        del r["samples"][15:18]
        self.write(r)
        b = self.row()
        self.assertFalse(b["covered"])
        self.assertEqual(len(b["window"]["gaps_ms"]), 1)

    def test_done_record_does_not_wait(self):
        r = record(T0, T0 + 30000)
        r["state"] = "done"
        self.write(r)
        clock = FakeClock()
        sr.for_row(self.path, T0 + 10000, T0 + 40000, clock=clock)
        self.assertEqual(clock.t, 0.0)

    # malformed records: recorded as an error, never contended, never an exception
    def test_malformed(self):
        bad_sample = record(T0, T0 + 45000)
        bad_sample["samples"][3]["foreign_cpu_pct"] = "12"
        bad_thr = record(T0, T0 + 45000)
        bad_thr["thresholds"]["gpu_ms"] = "50"
        bad_proc = record(T0, T0 + 45000, cpu=90.0)
        bad_proc["foreign"]["processes"] = 7
        for rec, why in (("{not json", "not JSON"), (dict(record(T0, T0 + 45000), format="example-job-record/2"),
                                                    "format"),
                         (bad_sample, "foreign_cpu_pct"), (bad_thr, "thresholds.gpu_ms"), ([1, 2], "object"),
                         (bad_proc, "malformed")):
            self.write(rec)
            b = self.row()
            self.assertIn(why, b.get("error", ""), b)
            self.assertFalse(b["contended"])
            self.assertFalse(b["covered"])

    def test_missing_file(self):
        b = sr.for_row(os.path.join(self.d, "nope.json"), T0, T0 + 1000, clock=FakeClock())
        self.assertIn("not readable", b["error"])
        self.assertFalse(b["contended"])

    # samples_path (JSONL) is preferred; a last line without its newline is being written and left out
    def test_samples_path(self):
        r = record(T0, T0 + 5000)          # the record's own samples[] lag behind
        sp = os.path.join(self.d, "42.json.samples.jsonl")
        r["samples_path"] = sp
        lines = [json.dumps(s) for s in record(T0, T0 + 45000, cpu=40.0)["samples"]]
        with open(sp, "w") as fh:
            fh.write("\n".join(lines) + "\n" + lines[-1][:20])
        self.write(r)
        b = self.row()
        self.assertEqual(b["samples_source"], "samples_path")
        self.assertTrue(b["covered"])
        self.assertTrue(b["contended"])

    def test_samples_path_bad_line_is_malformed(self):
        r = record(T0, T0 + 45000)
        sp = os.path.join(self.d, "s.jsonl")
        r["samples_path"] = sp
        with open(sp, "w") as fh:
            fh.write(json.dumps(r["samples"][0]) + "\n{oops\n")
        self.write(r)
        self.assertIn("malformed", self.row()["error"])

    def test_job_env(self):
        self.assertIsNone(sr.job_env({}))
        self.assertIsNone(sr.job_env({"SLURM_JOB_ID": "7"}))           # an ID alone is some other scheduler
        self.assertEqual(sr.job_env({"EXAMPLE_JOB_ID": "7", "EXAMPLE_JOB_RECORD": "/r.json", "EXAMPLE_JOB_MODE": "bench"}),
                         {"prefix": "EXAMPLE", "job_id": "7", "record": "/r.json", "mode": "bench"})
        self.write(record(T0, T0 + 1000))
        env = {"A_JOB_ID": "1", "A_JOB_RECORD": "/nonexistent.json", "B_JOB_ID": "2", "B_JOB_RECORD": self.path}
        self.assertEqual(sr.job_env(env)["prefix"], "B")                 # the one whose record exists


FAKE_JOB = """#!/bin/sh
if [ "$1" = "--help" ]; then echo "usage: example-job [--gpu|--exclusive%s] --name NAME -- CMD"; exit 0; fi
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do shift; done
[ "$#" -gt 0 ] && shift
exec "$@"
"""

FAKE_WRAPPER_JOB = """#!/bin/sh
if [ "$1" = "--help" ]; then echo "usage: example-job [--gpu|--exclusive] --name NAME -- CMD"; exit 0; fi
if [ "$1" = "run" ] && [ "$2" = "--help" ]; then echo "usage: example-job run [--gpu|--bench] --name NAME -- CMD"; exit 0; fi
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do shift; done
[ "$#" -gt 0 ] && shift
exec "$@"
"""


class GpuQueue(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="gpu queue test ")   # a space, like ~/Library/Application Support
        self.lock = os.path.join(self.d, "gpu.lock")
        self.saved = (gpu_queue.QUEUE_FILE, gpu_queue.CANONICAL)
        gpu_queue.QUEUE_FILE = os.path.join(self.d, "gpu.queue")
        gpu_queue.CANONICAL = self.lock
        gpu_queue._probe.clear()

    def tearDown(self):
        gpu_queue.QUEUE_FILE, gpu_queue.CANONICAL = self.saved
        gpu_queue._probe.clear()
        shutil.rmtree(self.d, True)

    def fake_job(self, bench=True, where="bin"):
        b = os.path.join(self.d, where)
        os.makedirs(b, exist_ok=True)
        p = os.path.join(b, "example-job")
        with open(p, "w") as fh:
            fh.write(FAKE_JOB % ("|--bench" if bench else ""))
        os.chmod(p, 0o755)
        return p

    def test_lockf_without_a_queue(self):
        mode, pre, _ = gpu_queue.prefix("row", [self.lock], env={})
        self.assertEqual(mode, "lockf")
        self.assertEqual(pre, ["lockf", "-k", self.lock, "env", "GPU_QUEUE_MODE=lockf"])
        self.assertTrue(os.path.exists(self.lock))

    def test_queue_without_bench_keeps_lockf(self):
        self.assertEqual(gpu_queue.prefix("row", [self.lock], env={"GPU_QUEUE_CMD": self.fake_job(bench=False)})[0],
                         "lockf")

    def test_queue_wrapper_run_help(self):
        b = os.path.join(self.d, "wrap")
        os.makedirs(b, exist_ok=True)
        p = os.path.join(b, "wrap-job")
        with open(p, "w") as fh:
            fh.write(FAKE_WRAPPER_JOB)
        os.chmod(p, 0o755)
        mode, pre, notes = gpu_queue.prefix("row-16k", [self.lock], env={"GPU_QUEUE_CMD": p})
        self.assertEqual(mode, "wrap-job --bench")
        self.assertEqual(pre, [p, "--bench", "--name", "row-16k", "--", "env", "GPU_QUEUE_MODE=wrap-job --bench"])
        self.assertEqual(notes, [])

    def test_queue_from_env(self):
        p = self.fake_job()
        mode, pre, notes = gpu_queue.prefix("row-16k", [self.lock], env={"GPU_QUEUE_CMD": p})
        self.assertEqual(mode, "example-job --bench")
        self.assertEqual(pre, [p, "--bench", "--name", "row-16k", "--", "env", "GPU_QUEUE_MODE=example-job --bench"])
        self.assertEqual(notes, [])

    def test_queue_by_name_on_path(self):
        p = self.fake_job()
        env = {"GPU_QUEUE_CMD": "example-job", "PATH": os.path.dirname(p) + ":/usr/bin:/bin"}
        self.assertEqual(gpu_queue.prefix("row", [self.lock], env=env)[1][0], p)

    def test_queue_from_file(self):
        p = self.fake_job(where="Application Support/Queue/bin")
        with open(gpu_queue.QUEUE_FILE, "w") as fh:
            fh.write(p + "\n")
        mode, pre, _ = gpu_queue.prefix("row", [self.lock], env={})
        self.assertEqual(pre[0], p)                  # a path with a space stays one argument
        self.assertNotIn("lockf", pre)

    def test_separate_lock_file_is_reported_not_taken(self):
        open(self.lock, "w").close()
        link = os.path.join(self.d, "linked.lock")
        os.link(self.lock, link)                       # a hard link is the same lock: no note
        other = os.path.join(self.d, "old.lock")
        mode, pre, notes = gpu_queue.prefix("row", [self.lock, link, other], env={"GPU_QUEUE_CMD": self.fake_job()})
        self.assertNotIn("lockf", pre)
        self.assertEqual(len(notes), 1)
        self.assertIn(other, notes[0])
        self.assertNotIn(link, notes[0])

    def test_inside_a_queue_job_never_locks(self):
        env = {"GPU_QUEUE_CMD": self.fake_job(), "EXAMPLE_JOB_ID": "42", "EXAMPLE_JOB_RECORD": "/r.json",
               "EXAMPLE_JOB_MODE": "bench", "GPU_QUEUE_MODE": "example-job --bench"}
        mode, pre, _ = gpu_queue.prefix("row", [self.lock], env=env)
        self.assertEqual(mode, "example-job --bench")
        self.assertEqual(pre, ["env", "GPU_QUEUE_MODE=example-job --bench"])
        del env["GPU_QUEUE_MODE"]
        self.assertEqual(gpu_queue.prefix("row", [self.lock], env=env)[:2], ("queue job", ["env", "GPU_QUEUE_MODE=queue job"]))

    def test_locks_held_and_none(self):
        self.assertEqual(gpu_queue.prefix("row", [self.lock], env={"LOCKS_HELD": "1", "GPU_QUEUE_MODE": "lockf"})[:2],
                         ("lockf", ["env", "GPU_QUEUE_MODE=lockf"]))
        self.assertEqual(gpu_queue.prefix("row", [], env={})[:2], ("none", ["env", "GPU_QUEUE_MODE=none"]))

    def test_shell_helper(self):
        # gpu_queue.inc keeps a path with spaces as one argument and runs the job through the fake queue
        p = self.fake_job(where="Application Support/Queue/bin")
        env = dict(os.environ, GPU_QUEUE_CMD=p, HOME=self.d)
        for k in [k for k in env if k.endswith("_JOB_RECORD") or k in ("LOCKS_HELD", "GPU_QUEUE_MODE")]:
            env.pop(k)
        script = ('set -euo pipefail; source "%s/gpu_queue.inc"; GPU_QUEUE_LOCKS=("%s"); gpu_queue "my row"; '
                  'echo "$GPU_QUEUE_MODE"; echo "${GPU_QUEUE[0]}"; "${GPU_QUEUE[@]}" sh -c \'echo "$GPU_QUEUE_MODE"\''
                  % (HERE, self.lock))
        out = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.splitlines(), ["example-job --bench", p, "example-job --bench"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
