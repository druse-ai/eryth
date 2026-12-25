#!/usr/bin/env python3
"""Unit tests for tools/rowguard.py that need no GPU and run no benchmark: the system probes (ioreg, ps, vm_stat,
sysctl, thermal pressure) and the row command are fakes, and the clock is virtual, so a test takes milliseconds.

  python3 tools/test_rowguard.py          (stdlib only)

Covers: a failed probe never passes the pre-start gates (the row is refused) and marks a running row contended, with
the failure listed in probe_failures; gpu_clients() attributes GPU time per ioreg object; the listed apps are paused
before the gates run, and the row's baselines are taken after the gates, right before the start; in a GPU queue job,
the job record's window adds contention and never removes it (fixture records: clean, contended, ending before the
row, malformed). Also runs tools/test_job_queue.py (the record reader and tools/gpu_queue.py).
"""
import atexit
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rowguard as rg  # noqa: E402
import test_job_queue as tsq  # noqa: E402
from test_job_queue import GpuQueue, RecordWindow  # noqa: E402,F401  (run with these tests in CI)

TMP = tempfile.mkdtemp(prefix="rowguard-test-")
atexit.register(shutil.rmtree, TMP, True)   # registered before main()'s own handlers, so it runs after them
# never touch the real ~/.cache/rowguard.* files (also not from the atexit and signal handlers main() installs)
rg.Pauser.STATE = os.path.join(TMP, "paused")
rg.Pauser.CONT_AT = os.path.join(TMP, "paused_cont_at")
rg.LAST_ROW_END = os.path.join(TMP, "last_row_end")
rg.GPU_IDLE_S, rg.GPU_IDLE_MAX, rg.IDLE_WINDOW_S = 1.0, 30.0, 2.0
rg.disk_bytes = lambda pid: None   # per-process disk bytes: none readable (other users' processes)
rg._libproc = rg._libproc or object()

AGX_DUMP = """+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x1, !registered, !matched, active, busy 0, retain 5>
    {
      "AppUsage" = ({"API"="Metal","lastSubmittedTime"=1,"accumulatedGPUTime"=5000000000})
    }

+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x2, !registered, !matched, active, busy 0, retain 5>
    {
      "IOUserClientCreator" = "pid 42, victim"
      "AppUsage" = ()
    }

+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x3, !registered, !matched, active, busy 0, retain 5>
    {
      "AppUsage" = ({"API"="Metal","accumulatedGPUTime"=100},{"API"="Metal","accumulatedGPUTime"=200})
      "IOUserClientCreator" = "pid 7, two"
    }

| +-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x4, !registered, !matched, active, busy 0, retain 5>
|     {
|       "IOUserClientCreator" = "pid 7, two"
|       "AppUsage" = ({"API"="Metal","accumulatedGPUTime"=300})
|     }
"""


class Clock:
    def __init__(self):
        self.t = time.time()   # file mtimes (rowguard's rest clock) are real times

    def time(self):
        return self.t

    def sleep(self, d):
        self.t += d


class World:
    """The fake machine. fail = {probe: when}, when "always", "baseline" (after the gates, before the start) or "row"
    (after the start)."""

    def __init__(self, fail=None, pressure="nominal", gpu_temp=41.0):
        self.fail = fail or {}
        self.pressure = pressure
        self.gpu_temp = gpu_temp
        self.started = False
        self.events = []      # (event, virtual time)
        self.clock = Clock()

    def failing(self, probe):
        when = self.fail.get(probe)
        return when == "always" or (when == "baseline" and rg.PHASE[0] == "row" and not self.started) or \
            (when == "row" and self.started)

    def sh(self, cmd):
        me, pp = os.getpid(), os.getppid()
        if "IOAccelerator" in cmd:
            self.events.append(("gate_gpu_util", self.clock.t))
            return None if self.failing("gpu_util") else '"PerformanceStatistics" = {"Device Utilization %"=0}'
        if "AGXDeviceUserClient" in cmd:
            self.events.append(("gpu_clients", self.clock.t))
            return None if self.failing("gpu_clients") else \
                '+-o AGXDeviceUserClient  <class AGXDeviceUserClient>\n  {\n    "AppUsage" = ' \
                '({"accumulatedGPUTime"=1000})\n    "IOUserClientCreator" = "pid 399, WindowServer"\n  }\n'
        if "IOBlockStorageDriver" in cmd:
            self.events.append(("sys_disk_bytes", self.clock.t))
            return None if self.failing("sys_disk_bytes") else '"Statistics" = {"Bytes (Read)"=1000,"Bytes (Write)"=2000}'
        if cmd == "vm_stat":
            self.events.append(("swap_io_bytes", self.clock.t))
            return None if self.failing("vm_stat") else \
                "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nSwapins:  0.\nSwapouts:  0.\n"
        if cmd.startswith("ps -Ao"):
            self.events.append(("ps", self.clock.t))
            if self.failing("ps"):
                return None
            return (f"{me} {pp} {me} 1.0 0:00.50 python3 rowguard\n"
                    f"{pp} 1 {pp} 0.0 0:00.10 bash driver\n"
                    "1 0 1 0.0 0:01.00 /sbin/launchd\n"
                    "777777 1 777777 0.0 0:02.00 /usr/libexec/somedaemon\n")
        if cmd.startswith("ps -axo"):
            return ""
        if cmd == "sysctl vm.swapusage":
            return None if self.failing("swap") else "vm.swapusage: total = 0.00M  used = 0.00M  free = 0.00M"
        if "memorystatus_vm_pressure_level" in cmd:
            return None if self.failing("mem_pressure") else "1\n"
        raise AssertionError("unexpected command " + cmd)


def run_guard(world, pause_sleep=0.0):
    """Run rowguard.main() against the fake world; returns (exit code, info dict)."""
    rg.FAILS.clear()
    rg.PHASE[0] = "pre_start"
    rg.CPUT.clear()
    rg.sh = world.sh
    rg.time = world.clock

    class FakeThermal(rg.Thermal):
        def __init__(self):
            self.smc = self.tp = None
            self.rest_s = self.gpu_temp_max = 0.0

        def read(self):
            return {"thermal_pressure": None if world.failing("thermal_pressure") else world.pressure,
                    "gpu_temp_c": world.gpu_temp, "cpu_temp_c": 45.0}
    rg.Thermal = FakeThermal

    real_stop = rg.Pauser.stop

    def stop(self, first=False):
        world.events.append(("pause_first" if first else "pause", world.clock.t))
        if first:
            world.clock.sleep(pause_sleep)   # the wait for pause_min_run_s
        return real_stop(self, first=False)
    rg.Pauser.stop = stop

    class FakePopen:
        polls = 0

        def __init__(self, cmd, start_new_session=False):
            world.started = True
            world.events.append(("popen", world.clock.t))
            self.pid, self.returncode = 4242424, None

        def poll(self):
            FakePopen.polls += 1
            if FakePopen.polls > 4:   # the row "runs" for a few 1 s scans
                self.returncode = 0
            return self.returncode

    class FakeSubprocess:
        Popen = FakePopen
    rg.subprocess = FakeSubprocess
    info_path = os.path.join(TMP, "info.json")
    for f in (info_path, rg.LAST_ROW_END):
        if os.path.exists(f):
            os.remove(f)
    sys.argv = ["rowguard.py", info_path, "fake-row"]
    try:
        rg.main()
        code = 0
    except SystemExit as e:
        code = e.code
    finally:
        rg.Pauser.stop = real_stop
    return code, json.load(open(info_path))


def probes(info, phase=None):
    return {x["probe"] for x in info.get("probe_failures", []) if phase is None or x["phase"] == phase}


class Real:
    """The real rowguard objects the tests replace, restored after each test."""
    names = ("sh", "time", "Thermal", "subprocess")

    def save(self):
        self.saved = {n: getattr(rg, n) for n in self.names}

    def restore(self):
        for n, v in self.saved.items():
            setattr(rg, n, v)


class TestRowguard(unittest.TestCase):
    def setUp(self):
        self.real = Real()
        self.real.save()

    def tearDown(self):
        self.real.restore()

    # --- the fake world itself: a clean machine runs the row and finds nothing
    def test_clean_row(self):
        code, info = run_guard(World())
        self.assertEqual(code, 0)
        self.assertFalse(info["contended_pid_rule"], info)
        self.assertFalse(info["contended_probe"])
        self.assertFalse(info["contended_thermal"])
        self.assertEqual(info["probe_failures"], [])

    # --- B7: a failed probe before the start keeps the gate closed: the row is refused (exit 75)
    def test_gpu_util_failure_refuses(self):
        code, info = run_guard(World(fail={"gpu_util": "always"}))
        self.assertEqual(code, 75)
        self.assertIn("probe failed", info["refused"])
        self.assertIn("gpu_util", info["refused"])
        self.assertIn("gpu_util", probes(info, "pre_start"))

    def test_gpu_clients_failure_refuses(self):
        code, info = run_guard(World(fail={"gpu_clients": "always"}))
        self.assertEqual(code, 75)
        self.assertIn("gpu_clients", info["refused"])

    def test_thermal_pressure_unreadable_refuses(self):
        code, info = run_guard(World(fail={"thermal_pressure": "always"}))
        self.assertEqual(code, 75)
        self.assertIn("thermal_pressure", info["refused"])
        self.assertIn("thermal_pressure", probes(info, "pre_start"))

    def test_sys_disk_failure_refuses(self):
        # was: a missing disk counter read as 0 MB/s, so the machine looked quiet
        code, info = run_guard(World(fail={"sys_disk_bytes": "always"}))
        self.assertEqual(code, 75)
        self.assertIn("sys_disk_bytes", info["refused"])

    def test_ps_failure_refuses(self):
        code, info = run_guard(World(fail={"ps": "always"}))
        self.assertEqual(code, 75)
        self.assertIn("ps", info["refused"])

    def test_memory_probe_failure_refuses(self):
        code, info = run_guard(World(fail={"swap": "always"}))
        self.assertEqual(code, 75)
        self.assertIn("swap", info["refused"])

    # --- B7: a failed probe at the baselines or during the row marks the row contended
    def test_gpu_clients_failure_during_row_is_contended(self):
        code, info = run_guard(World(fail={"gpu_clients": "row"}))
        self.assertEqual(code, 0)
        self.assertTrue(info["contended_probe"])
        self.assertTrue(info["contended_pid_rule"])
        self.assertIn("gpu_clients", probes(info, "row"))

    def test_sys_disk_failure_during_row_is_contended(self):
        # was: disk_scan returned early and the unattributed-disk flag stayed False
        code, info = run_guard(World(fail={"sys_disk_bytes": "row"}))
        self.assertTrue(info["contended_pid_rule"])
        self.assertIn("sys_disk_bytes", probes(info, "row"))
        self.assertIsNone(info["disk_unattributed"]["system_mb"])

    def test_sys_disk_failure_at_baseline_is_contended(self):
        code, info = run_guard(World(fail={"sys_disk_bytes": "baseline"}))
        self.assertEqual(code, 0)
        self.assertTrue(info["contended_pid_rule"])
        self.assertIn("sys_disk_bytes", probes(info, "row"))

    def test_vm_stat_failure_during_row_is_contended(self):
        code, info = run_guard(World(fail={"vm_stat": "row"}))
        self.assertTrue(info["contended_pid_rule"])
        self.assertIn("swap_io_bytes", probes(info, "row"))

    def test_ps_failure_during_row_is_contended(self):
        code, info = run_guard(World(fail={"ps": "row"}))
        self.assertEqual(code, 0)
        self.assertTrue(info["contended_pid_rule"])
        self.assertIn("ps", probes(info, "row"))

    def test_thermal_failure_during_row_is_recorded_only(self):
        code, info = run_guard(World(fail={"thermal_pressure": "row"}))
        self.assertEqual(code, 0)
        self.assertFalse(info["contended_pid_rule"])
        self.assertIn("thermal_pressure", probes(info, "row_record"))

    def test_missing_gpu_temperature_is_recorded(self):
        # a laptop's power-gated GPU sensor reads nothing: the row runs (the gate does not use it), and says so
        code, info = run_guard(World(gpu_temp=None))
        self.assertEqual(code, 0)
        self.assertFalse(info["contended_pid_rule"])
        self.assertEqual(info["thermal_start"]["no_reading"], ["gpu_temp_c"])
        self.assertIn("gpu_temp_c", probes(info, "start_record"))
        code, info = run_guard(World())
        self.assertEqual(info["thermal_start"]["no_reading"], [])

    def test_hot_start_is_refused(self):
        code, info = run_guard(World(pressure="moderate"))
        self.assertEqual(code, 75)
        self.assertIn("thermal", info["refused"])

    # --- B9: GPU time per ioreg object, never carried over to the next object's creator
    def test_gpu_clients_per_object(self):
        got = rg.parse_gpu_clients(AGX_DUMP)
        self.assertEqual(got[42], ("victim", 0))      # the creatorless object's 5 s are not credited to pid 42
        self.assertEqual(got[7], ("two", 600))        # both objects of pid 7, key order either way
        self.assertEqual(set(got), {7, 42})

    def test_gpu_clients_real_ioreg_format(self):
        w = World()
        rg.sh = w.sh
        self.assertEqual(rg.gpu_clients(), {399: ("WindowServer", 1000)})
        w.fail["gpu_clients"] = "always"
        self.assertIsNone(rg.gpu_clients())

    # --- B8: apps paused before the gates; baselines after the gates, right before the start
    def test_order_pause_gates_baselines(self):
        w = World()
        code, info = run_guard(w, pause_sleep=15.0)
        self.assertEqual(code, 0)
        ev = [e for e, _ in w.events]
        first_gate = ev.index("gate_gpu_util")
        last_gate = len(ev) - 1 - ev[::-1].index("gate_gpu_util")
        popen = ev.index("popen")
        self.assertEqual(ev[0], "pause_first")                     # before any gate reads
        self.assertLess(ev.index("pause_first"), first_gate)
        self.assertNotIn("pause_first", ev[first_gate:])           # the pause wait never comes after the gates
        between = ev[last_gate + 1:popen]
        for probe in ("gpu_clients", "ps", "sys_disk_bytes", "swap_io_bytes"):
            self.assertIn(probe, between, "baseline %s not taken between the gates and the start" % probe)
        t_gate = w.events[last_gate][1]
        t_popen = w.events[popen][1]
        self.assertLess(t_popen - t_gate, 1.0)                     # no 15 s sleep between the gates and the start


class TestJobRecord(unittest.TestCase):
    """rowguard v8 in a GPU queue job: EXAMPLE_JOB_RECORD points to a fixture record whose samples are on the
    fake world's clock."""
    ENV = ("EXAMPLE_JOB_ID", "EXAMPLE_JOB_RECORD", "EXAMPLE_JOB_MODE", "GPU_QUEUE_MODE")

    def setUp(self):
        self.real = Real()
        self.real.save()
        self.saved_env = {k: os.environ.pop(k, None) for k in self.ENV}
        self.rec = os.path.join(TMP, "record.json")

    def tearDown(self):
        self.real.restore()
        for k, v in self.saved_env.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v

    def guard(self, rec, world=None):
        world = world or World()
        if rec is not None:
            with open(self.rec, "w") as fh:
                fh.write(rec(world.clock.t * 1000) if callable(rec) else rec)
            os.environ.update(EXAMPLE_JOB_ID="42", EXAMPLE_JOB_RECORD=self.rec, EXAMPLE_JOB_MODE="bench",
                              GPU_QUEUE_MODE="example-job --bench")
        return run_guard(world)

    @staticmethod
    def fixture(until_s=1000, **kw):
        return lambda t0: json.dumps(tsq.record(t0 - 100000, t0 + until_s * 1000, **kw))

    def test_clean_record(self):
        code, info = self.guard(self.fixture())
        self.assertEqual(code, 0)
        self.assertIn("rowguard v8", info["rule"])
        self.assertEqual(info["queue_mode"], "example-job --bench")
        self.assertEqual(info["queue_job"]["job_id"], "42")
        b = info["job_record"]
        self.assertNotIn("error", b)
        self.assertTrue(b["covered"])
        self.assertEqual(b["services_paused"], ["stt"])
        self.assertGreater(b["window"]["samples"], 0)
        self.assertFalse(info["contended_job_record"])
        self.assertFalse(info["contended"])
        self.assertTrue(os.path.exists(os.path.join(TMP, "info.job-record.json")))

    def test_contended_record_marks_a_clean_row(self):
        code, info = self.guard(self.fixture(cpu=60.0))
        self.assertFalse(info["contended_rowguard"])
        self.assertTrue(info["contended_job_record"])
        self.assertTrue(info["contended"])

    def test_clean_record_never_clears_rowguard(self):
        code, info = self.guard(self.fixture(), World(fail={"ps": "row"}))
        self.assertTrue(info["contended_pid_rule"])
        self.assertFalse(info["contended_job_record"])
        self.assertTrue(info["contended"])

    def test_record_ending_before_the_row(self):
        w = World()
        code, info = self.guard(self.fixture(until_s=1), w)
        b = info["job_record"]
        self.assertFalse(b["covered"])
        self.assertIn("does not cover", b["error"])
        self.assertGreaterEqual(b["waited_s"], 3.0)
        self.assertFalse(info["contended"])

    def test_malformed_record(self):
        code, info = self.guard("{\"format\": \"example-job-record/1\", \"samples\": [{\"t_ms\": \"x\"}]}")
        self.assertEqual(code, 0)
        self.assertIn("malformed", info["job_record"]["error"])
        self.assertFalse(info["contended_job_record"])
        self.assertFalse(info["contended"])

    def test_without_a_job(self):
        os.environ["GPU_QUEUE_MODE"] = "lockf"
        code, info = self.guard(None)
        self.assertNotIn("job_record", info)
        self.assertIsNone(info["queue_job"])
        self.assertEqual(info["queue_mode"], "lockf")
        self.assertFalse(info["contended"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
