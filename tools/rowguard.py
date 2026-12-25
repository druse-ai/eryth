#!/usr/bin/env python3
"""Run one benchmark row (normally `tools/bench.sh ...`) inside the GPU lock, and judge whether anything else on the
machine competed with it by process id and measured CPU and GPU time, never by process name or a %CPU peak.

  rowguard.py INFO_JSON CMD...      run CMD as one row inside the GPU lock (a GPU job queue or `lockf -k`, as
                                    tools/gpu_queue.py decides; rowguard takes no lock itself); exit code of CMD,
                                    75 = refused
  rowguard.py --cont-leftovers      continue (SIGCONT) apps a killed rowguard left stopped (see pause_during_row)

Why: a name-based ignore list let another job of the same engine pass as "ours", and ps %CPU (a decaying
short-window estimate) flagged rows for system daemons that used well under 1 % of a core over the row.

1. Before CMD starts (inside the lock), rowguard first stops the pause_during_row apps (below), then waits up to
   GPU_IDLE_MAX (600) s for:
   - memory: swap used <= SWAP_MAX_MB (2048) and kern.memorystatus_vm_pressure_level 1 (ALLOW_SWAP=1 skips this);
   - an idle GPU: ioreg IOAccelerator "Device Utilization %" reads 0 for GPU_IDLE_S (3) s in a row and no process
     gains GPU time (per-process accumulatedGPUTime of every AGXDeviceUserClient) meanwhile;
   - a quiet machine: over the last IDLE_WINDOW_S (10) s, all other processes together use less than CPU_IDLE_MAX
     (50) % of one core (ps TIME deltas) and the system disk moves less than DISK_IDLE_MBS (20) MB/s
     (IOBlockStorageDriver byte counters); recorded as idle_pre. A GPU-idle check alone misses a CPU or disk burst
     (a copy, a build) that would still be running when the row starts;
   - thermal state: macOS thermal pressure nominal (a pressure that cannot be read does not pass); and, when
     rowguard.conf (next to this script) sets them, rest_s
     seconds since the previous row on this machine ended or the hottest GPU sensor below gpu_temp_max C. Laptops
     throttle when rows run back to back, so give them e.g. {"rest_s": 60, "gpu_temp_max": 60}.
   If any condition still fails at the end, the row is refused: exit 75, nothing run (callers retry). The baselines
   of the row (per-process GPU time, CPU seconds and disk bytes, system disk and swap I/O) are read after the gates
   pass, right before CMD starts.
2. CMD runs in its own session and process group. Every second the
   process table is read. The row's own processes are CMD's pid, its descendants and its process group.
   - Foreign CPU: a process outside the row's tree is foreign when the CPU seconds it used during the row (ps TIME,
     cumulative, read at the start and every second) average more than CPU_AVG_MAX (5) % of one core, or exceed
     CPU_S_MAX (3) s in a row shorter than 60 s. The ps %CPU peak is kept per pid in cpu_evidence, as a record only.
   - Foreign GPU: a process outside the tree that gains more than FOREIGN_GPU_MS (50) ms of GPU time and more than
     1 % of the row's wall time; or one that opens a GPU client during the row and either gains GPU time or exits
     before the row ends (per-process GPU time is credited lazily, so a short job can finish unseen). A new client
     still alive with no GPU time is only recorded.
   - Foreign disk I/O: per process from proc_pid_rusage (bytes read + written; mmap page-ins count, page-cache hits
     do not), foreign when a process outside the tree moves more than DISK_FOREIGN_MB (200) MB over the row or more
     than DISK_FOREIGN_MBS (50) MB/s over any DISK_WINDOW_S (10) s window. proc_pid_rusage cannot read other users'
     processes (root daemons), so the I/O no readable process accounts for (system bytes minus every readable
     process's bytes minus swap I/O) has the same limits, its total allowed to grow by DISK_UNATTR_ALLOW_MBS (0.5)
     per second of the row. Swap I/O counts as the row's (the memory check starts it with swap clean). An own
     process that starts and exits between two 1 s scans is not seen, and its I/O counts as unattributed.
   - Helpers: a system helper (e.g. MTLCompilerService compiling the row's shaders) whose macOS "responsible pid"
     (responsibility_get_pid_responsible_for_pid) is one of the row's pids, or is rowguard's own responsible pid while
     everything under that pid is rowguard's chain or the row, works for the row: own_helpers, not foreign. Under
     ssh + nohup this is exact; in a GUI terminal the responsible pid is the terminal app, and helpers stay foreign.
3. After CMD exits, leftovers of the process group get SIGTERM (SIGKILL after 30 s), and rowguard waits until every
   recorded own pid has exited, so the lock is held until the row's whole process tree is gone.
4. Failed probes fail closed. A probe that cannot be read (ioreg, ps, vm_stat or sysctl failing or timing out, output
   without the expected field, the thermal pressure key) never counts as idle or as zero: before the start it keeps
   the machine "busy", so a probe that keeps failing gets the row refused; from the baselines to the end of the row
   it marks the row contended (contended_probe, folded into contended_pid_rule). Each failure is listed in
   probe_failures as {probe, phase, count}. Thermal readings during the row are a record only, so their failures are
   listed but do not mark the row. A temperature that reads nothing at the start (power-gated sensors on some laptops)
   is listed in thermal_start.no_reading and as a "start_record" failure: with gpu_temp_max 0 the gate does not use
   it, and with gpu_temp_max > 0 a missing reading never counts as cool (only the rest does).

5. Under a GPU job queue (`QUEUE --bench`, tools/gpu_queue.py; P_JOB_ID and P_JOB_RECORD set, tools/job_record.py)
   the job already holds ~/.cache/gpu.lock, and the queue has waited for a quiet machine, paused or deprioritized the
   services its policy names and samples every process outside the job into a contention record. After the row's tree has exited (before the
   paused apps continue), rowguard waits up to 3 s for a record sample that ends at or after the row end, slices the
   samples to [row start, row end] and judges that window by the record's thresholds (tools/job_record.py). The
   row is contended when rowguard's own rule (contended_rowguard: contended_pid_rule or contended_thermal) OR the
   window (contended_job_record) says so; the record can add contention, never remove it. A record that is missing,
   malformed, of another format or does not cover the window adds nothing and says why in job_record.error; rowguard's
   own sampling (1.-4.) always runs, as the fallback and as the cross-check. The record as read and the window's
   samples are copied next to INFO_JSON (<info>.job-record.json, <info>.job-record.samples.jsonl) with the record's
   sha256 in the block.

pause_during_row (rowguard.conf, optional): executable path prefixes under /Applications of desktop apps to stop
(SIGSTOP) right before the row and continue (SIGCONT) right after its tree has exited, e.g. a chat app that wakes up
often. The apps then run at least pause_min_run_s (20) s between two rows. They are always continued: on normal exit,
on an exception, and on SIGTERM/SIGINT/SIGHUP. A SIGKILLed rowguard cannot continue them, so every rowguard start
first continues any stopped process under the prefixes and any pid left in ~/.cache/rowguard.paused; run
`rowguard.py --cont-leftovers` to do the same by hand. System daemons are never paused.

INFO_JSON gets: rule, gpu_idle_wait_s, gpu_util_pre, idle_pre, swap_mb_pre, mem_pressure_level_pre, thermal_start,
thermal_max_during, contended_thermal, own_procs, own_helpers, cpu_evidence {pid: cmd, cpu_s, avg_pct, ps_peak_pct,
foreign}, foreign_cpu {pid: [cmd, avg %, responsible pid, CPU s]}, foreign_gpu_ms, foreign_gpu_clients_new(_flagged),
own_gpu_ms, gpu_attribution, disk_evidence {pid: cmd, mb, max_mbs, foreign}, foreign_disk {pid: [cmd, MB, max MB/s]},
own_disk_mb, disk_unattributed, contended_disk, paused_during_row, leftovers_killed, probe_failures, contended_probe,
contended_pid_rule, queue_mode (<queue> --bench, lockf, none, unknown), queue_job {prefix, job_id, record, mode},
job_record {record, sha256, job_id, queue_mode, services, services_paused, held, quiet, mem_bw, job_foreign, job_contended,
window {foreign_cpu_s, foreign_cpu_avg_pct, foreign_gpu_ms, foreign_disk_mb, covered, gaps_ms, contended_reasons, ...},
covered, contended, error}, contended_rowguard, contended_job_record, contended. A row is contended (`contended`) when
contended_pid_rule (foreign CPU, GPU or disk, or a failed probe), contended_thermal (started above nominal pressure)
or contended_job_record (the job record's window) is true; callers redo it.
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
import ctypes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import job_record  # noqa: E402

try:
    _resp = ctypes.CDLL(None).responsibility_get_pid_responsible_for_pid
    _resp.restype, _resp.argtypes = ctypes.c_int, [ctypes.c_int]
except (AttributeError, OSError):
    _resp = None



def is_contended(g):
    """A rowguard verdict's reading for result tables: contended when any of its contended* fields is true (so a
    verdict field added later counts too)."""
    return any(v for k, v in (g or {}).items() if k.startswith("contended"))

def responsible(pid):
    try:
        return _resp(pid) if _resp else None
    except Exception:
        return None

try:
    _libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
except OSError:
    _libproc = None


class _RUsage(ctypes.Structure):  # struct rusage_info_v2 (sys/resource.h): uuid, then 18 uint64 counters
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [("f%d" % i, ctypes.c_uint64) for i in range(18)]


def disk_bytes(pid):
    """Bytes this process read from and wrote to disk since it started (ri_diskio_bytesread + ri_diskio_byteswritten;
    counts mmap page-ins, not page-cache hits). None when not readable: processes of other users (root daemons)."""
    if _libproc is None:
        return None
    r = _RUsage()
    try:
        if _libproc.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(2), ctypes.byref(r)) != 0:
            return None
    except Exception:
        return None
    return r.f16 + r.f17


def sys_disk_bytes():
    """Bytes read + written by every block storage driver since boot (IOBlockStorageDriver Statistics); None (and a
    recorded probe failure) when ioreg fails or shows no counters."""
    o = sh("ioreg -c IOBlockStorageDriver -r -w0 -d1")
    v = re.findall(r'"Bytes \((?:Read|Write)\)"=(\d+)', o or "")
    if not v:
        probe_failed("sys_disk_bytes")
        return None
    return sum(int(x) for x in v)


def swap_io_bytes():
    """Bytes of swap I/O since boot (vm_stat Swapins + Swapouts pages times the page size); None (and a recorded probe
    failure) when vm_stat fails or its output lacks the page size or the swap counters."""
    o = sh("vm_stat") or ""
    m = re.search(r"page size of (\d+) bytes", o)
    v = re.findall(r"^Swap(?:ins|outs):\s+(\d+)", o, re.M)
    if not m or len(v) != 2:
        probe_failed("swap_io_bytes")
        return None
    return sum(int(x) for x in v) * int(m.group(1))


# Probe failures (see 4. in the docstring): {(probe, phase): count}. PHASE is where main() is: "pre_start" (the gates),
# "row" (baselines, the row, the end of the row), "row_record" (thermal reads during the row: recorded only).
FAILS = {}
PHASE = ["pre_start"]


def probe_failed(name, phase=None):
    k = (name, phase or PHASE[0])
    FAILS[k] = FAILS.get(k, 0) + 1


def failures(phases=None):
    return [{"probe": n, "phase": ph, "count": c} for (n, ph), c in sorted(FAILS.items())
            if phases is None or ph in phases]


GPU_IDLE_S = float(os.environ.get("GPU_IDLE_S", 3))
GPU_IDLE_MAX = float(os.environ.get("GPU_IDLE_MAX", 600))
CPU_MAX = float(os.environ.get("CPU_MAX", 20))  # ps %CPU peak kept as evidence (record only)
FOREIGN_GPU_MS = float(os.environ.get("FOREIGN_GPU_MS", 50))


def sh(cmd):
    """stdout of cmd, or None when it could not run, timed out or exited non-zero."""
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
    except Exception:
        return None
    return r.stdout if r.returncode == 0 else None


def gpu_util():
    """IOAccelerator "Device Utilization %", or None (and a recorded probe failure) when it cannot be read."""
    m = re.search(r'"Device Utilization %"=(\d+)', sh("ioreg -r -d 1 -c IOAccelerator") or "")
    if not m:
        probe_failed("gpu_util")
        return None
    return int(m.group(1))


def parse_gpu_clients(text):
    """{pid: (name, accumulated GPU ns)} from `ioreg -l -w0 -r -c AGXDeviceUserClient` output, summed over each
    process's user clients. Each `+-o` object is read on its own: its AppUsage GPU time goes to the creator pid of the
    same object, so the order of the keys inside an object does not matter, and an object with no creator line is
    skipped (its time is attributed to nobody, never to a neighbouring object's pid)."""
    out = {}
    blocks, cur = [], None
    for line in text.splitlines():
        if line.lstrip(" |").startswith("+-o "):
            cur = []
            blocks.append(cur)
        elif cur is not None:
            cur.append(line)
    for b in blocks:
        ns, who = 0, None
        for line in b:
            if '"AppUsage"' in line:
                ns += sum(int(x) for x in re.findall(r'"accumulatedGPUTime"=(\d+)', line))
            m = re.search(r'"IOUserClientCreator" = "pid (\d+), ([^"]*)"', line)
            if m:
                who = (int(m.group(1)), m.group(2))
        if who is None:
            continue
        name, ns0 = out.get(who[0], (who[1], 0))
        out[who[0]] = (name, ns0 + ns)
    return out


def gpu_clients():
    """{pid: (name, accumulated GPU ns)} of every AGX user client, or None (and a recorded probe failure) when ioreg
    fails."""
    o = sh("ioreg -l -w0 -r -c AGXDeviceUserClient")
    if o is None:
        probe_failed("gpu_clients")
        return None
    return parse_gpu_clients(o)


SWAP_MAX_MB = float(os.environ.get("SWAP_MAX_MB", 2048))


def mem_ok():
    """(ok, swap used MB, kern.memorystatus_vm_pressure_level): swap <= SWAP_MAX_MB and pressure 1 (normal). A value
    that cannot be read is a probe failure and never ok (unless ALLOW_SWAP=1)."""
    m = re.search(r"used = ([\d.]+)M", sh("sysctl vm.swapusage") or "")
    swap = float(m.group(1)) if m else None
    try:
        lvl = int((sh("sysctl -n kern.memorystatus_vm_pressure_level") or "").strip())
    except ValueError:
        lvl = None
    if swap is None:
        probe_failed("swap")
    if lvl is None:
        probe_failed("mem_pressure")
    ok = os.environ.get("ALLOW_SWAP") == "1" or (swap is not None and swap <= SWAP_MAX_MB and lvl == 1)
    return ok, swap, lvl


CPUT = {}   # pid -> cumulative CPU seconds at the last procs() call


def parse_time(t):
    sec = 0.0
    for part in t.split(":"):
        sec = sec * 60 + float(part)
    return sec


def procs():
    """[(pid, ppid, pgid, pcpu, command)]; also refreshes CPUT (ps TIME, cumulative CPU seconds per pid). None (and a
    recorded probe failure, CPUT empty) when ps fails or lists no process."""
    rows = []
    CPUT.clear()
    o = sh("ps -Ao pid=,ppid=,pgid=,pcpu=,time=,command=")
    for line in (o or "").splitlines():
        f = line.split(None, 5)
        if len(f) == 6:
            try:
                rows.append((int(f[0]), int(f[1]), int(f[2]), float(f[3]), f[5][:160]))
                CPUT[int(f[0])] = parse_time(f[4])
            except ValueError:
                pass
    if not rows:
        probe_failed("ps")
        CPUT.clear()
        return None
    return rows


HERE = os.path.dirname(os.path.abspath(__file__))
LAST_ROW_END = os.path.expanduser("~/.cache/rowguard.last_row_end")   # one file per user: rest counts across drivers


class Thermal:
    """Thermal state without sudo, through machine_state.py's probes (SMC GPU/CPU temperatures, the thermal pressure
    notify key). Before a row starts, thermal pressure must be nominal, and either rest_s seconds have passed since
    the previous row on this machine ended or the hottest GPU sensor reads below gpu_temp_max C. Settings come from
    rowguard.conf next to this script (JSON), read on every row, so a running driver picks up a change."""

    def __init__(self):
        self.smc = self.tp = None
        try:
            sys.path.insert(0, HERE)
            import machine_state as ms
            try:
                self.smc = ms.SMC()
            except Exception:
                pass
            try:
                self.tp = ms.ThermalPressure()
            except Exception:
                pass
        except Exception:
            pass
        conf = {}
        try:
            conf = json.load(open(os.path.join(HERE, "rowguard.conf")))
        except (OSError, ValueError):
            pass
        self.rest_s = float(conf.get("rest_s", 0))
        self.gpu_temp_max = float(conf.get("gpu_temp_max", 0))  # 0: no temperature condition

    def read(self):
        r = {}
        for p in (self.smc, self.tp):
            if p is not None:
                try:
                    r.update(p.sample())
                except Exception:
                    pass
        return {k: r.get(k) for k in ("thermal_pressure", "gpu_temp_c", "cpu_temp_c")}

    def ok(self, since_last):
        t = self.read()
        if t["thermal_pressure"] is None:   # no probe, or it failed: never counts as nominal
            probe_failed("thermal_pressure")
        press_ok = t["thermal_pressure"] == "nominal"
        # an absent GPU reading (power-gated sensors read ~0 and are dropped) never counts as cool: then only rest counts
        cool = self.gpu_temp_max > 0 and t["gpu_temp_c"] is not None and t["gpu_temp_c"] < self.gpu_temp_max
        rested = since_last is None or since_last >= self.rest_s
        return press_ok and (rested or cool), t


def by_exe(prefixes):
    """[(pid, stat, exe)] of processes whose executable path starts with one of prefixes (ps comm = full path)."""
    out = []
    if not prefixes:
        return out
    for line in (sh("ps -axo pid=,stat=,comm=") or "").splitlines():
        f = line.split(None, 2)
        if len(f) == 3 and f[2].startswith(tuple(prefixes)):
            out.append((int(f[0]), f[1], f[2]))
    return out


class Pauser:
    """pause_during_row (rowguard.conf): executable path prefixes (under /Applications only) of desktop apps whose
    processes get SIGSTOP right before the row starts and SIGCONT right after its whole tree has exited. They are
    always continued: on normal exit, on an exception, on SIGTERM/SIGINT/SIGHUP to rowguard, and at the start of the
    next rowguard (a SIGKILLed rowguard cannot continue them, so every start continues any stopped process under the
    prefixes and any pid left in ~/.cache/rowguard.paused; `rowguard.py --cont-leftovers` does it by hand)."""

    STATE = os.path.expanduser("~/.cache/rowguard.paused")
    CONT_AT = os.path.expanduser("~/.cache/rowguard.paused_cont_at")

    def __init__(self, prefixes, min_run_s=20.0):
        self.prefixes = [x for x in prefixes if x and x.startswith("/Applications/")]
        self.min_run_s = min_run_s   # the apps run at least this long between two rows (messages flow between rows)
        self.paused = {}
        self.waited_s = 0.0
        self.leftover = self._continue_leftovers()

    def _continue_leftovers(self):
        done = []
        pids = set()
        try:
            pids = {int(x) for x in open(self.STATE).read().split()}
        except (OSError, ValueError):
            pass
        for pid, stat, exe in by_exe(self.prefixes):
            if stat.startswith("T") or pid in pids:
                if _kill(pid, signal.SIGCONT):
                    done.append([pid, exe])
        try:
            os.remove(self.STATE)
        except OSError:
            pass
        return done

    def stop(self, first=False):
        if first and self.prefixes:
            try:
                since = time.time() - float(open(self.CONT_AT).read())
            except (OSError, ValueError):
                since = None
            if since is not None and since < self.min_run_s:
                self.waited_s = round(self.min_run_s - since, 1)
                time.sleep(self.min_run_s - since)
        for pid, stat, exe in by_exe(self.prefixes):
            if pid not in self.paused and _kill(pid, signal.SIGSTOP):
                self.paused[pid] = exe
        if self.paused:
            open(self.STATE, "w").write(" ".join(map(str, self.paused)))

    def cont(self):
        for pid in list(self.paused):
            _kill(pid, signal.SIGCONT)
        if self.paused:
            try:
                open(self.CONT_AT, "w").write(str(time.time()))
            except OSError:
                pass
        try:
            os.remove(self.STATE)
        except OSError:
            pass

    def record(self):
        return [[pid, exe] for pid, exe in self.paused.items()]


# foreign CPU: measured CPU seconds over the row (see the module docstring)
CPU_AVG_MAX = float(os.environ.get("CPU_AVG_MAX", 5))
# CPU and disk quiet before the start, foreign disk I/O during the row (see the module docstring)
IDLE_WINDOW_S = float(os.environ.get("IDLE_WINDOW_S", 10))
CPU_IDLE_MAX = float(os.environ.get("CPU_IDLE_MAX", 50))     # % of one core, all other processes summed, over the window
DISK_IDLE_MBS = float(os.environ.get("DISK_IDLE_MBS", 20))   # system disk MB/s over the window
DISK_FOREIGN_MB = float(os.environ.get("DISK_FOREIGN_MB", 200))    # foreign disk bytes over the row
DISK_FOREIGN_MBS = float(os.environ.get("DISK_FOREIGN_MBS", 50))   # foreign disk MB/s over any DISK_WINDOW_S window
DISK_WINDOW_S = float(os.environ.get("DISK_WINDOW_S", 10))
# Unattributed I/O (other users' processes, the kernel) has a floor on an idle machine (an idle M5 Max: 0.09 MB/s),
# so its total may also grow by DISK_UNATTR_ALLOW_MBS per second of the row; a flat limit would flag long rows.
DISK_UNATTR_ALLOW_MBS = float(os.environ.get("DISK_UNATTR_ALLOW_MBS", 0.5))
CPU_S_MAX = float(os.environ.get("CPU_S_MAX", 3))


def cont_leftovers():
    """`rowguard.py --cont-leftovers`: continue every stopped process under the pause_during_row prefixes and any pid
    a killed rowguard left in ~/.cache/rowguard.paused. Run it if a guard was SIGKILLed and no row follows soon."""
    conf = {}
    try:
        conf = json.load(open(os.path.join(HERE, "rowguard.conf")))
    except (OSError, ValueError):
        pass
    done = Pauser(conf.get("pause_during_row") or []).leftover
    print(json.dumps({"continued": done}))


def queue_mode():
    """How this row was queued: GPU_QUEUE_MODE as tools/gpu_queue.py set it (<queue> --bench, lockf, none); in a queue
    job started some other way "queue job", else unknown (started by hand, outside the bench scripts)."""
    return os.environ.get("GPU_QUEUE_MODE") or ("queue job" if job_record.job_env() else "unknown")


def main():
    if sys.argv[1:] == ["--cont-leftovers"]:
        return cont_leftovers()
    if len(sys.argv) < 3:
        sys.exit("usage: rowguard.py INFO_JSON CMD... | rowguard.py --cont-leftovers")
    info_path, cmd = sys.argv[1], sys.argv[2:]
    me = os.getpid()
    info = {"rule": "rowguard v8 (pid tree, responsible-pid helpers, thermal gate, pause list, foreign CPU by CPU seconds, "
                    "CPU and disk idle before the start, foreign disk I/O, failed probes fail closed, gates after "
                    "the pause, baselines right before the start, start temperatures that read nothing listed, "
                    "job queue record window as a second verdict)",
            "queue_mode": queue_mode(), "queue_job": job_record.job_env(),
            "cpu_avg_max": CPU_AVG_MAX, "cpu_s_max": CPU_S_MAX, "foreign_gpu_ms_min": FOREIGN_GPU_MS,
            "idle_gate": {"window_s": IDLE_WINDOW_S, "cpu_max_pct_of_core": CPU_IDLE_MAX, "disk_max_mbs": DISK_IDLE_MBS},
            "disk_rule": {"foreign_mb": DISK_FOREIGN_MB, "foreign_mbs": DISK_FOREIGN_MBS, "window_s": DISK_WINDOW_S,
                          "unattributed_allow_mbs": DISK_UNATTR_ALLOW_MBS}}
    th = Thermal()
    conf = {}
    try:
        conf = json.load(open(os.path.join(HERE, "rowguard.conf")))
    except (OSError, ValueError):
        pass
    pauser = Pauser(conf.get("pause_during_row") or [], float(conf.get("pause_min_run_s", 20)))
    import atexit
    atexit.register(pauser.cont)   # also on an exception or sys.exit; SIGKILL is covered by the next start
    if pauser.leftover:
        info["paused_leftover_continued"] = pauser.leftover

    def on_signal(sig, frame):  # always continue paused apps, then die of the same signal
        pauser.cont()
        signal.signal(sig, signal.SIG_DFL)
        os.kill(os.getpid(), sig)
    for _sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(_sig, on_signal)
    last_file = LAST_ROW_END

    def since_last():
        try:
            return time.time() - os.path.getmtime(last_file)
        except OSError:
            return None
    info["thermal_gate"] = {"rest_s": th.rest_s, "gpu_temp_max": th.gpu_temp_max,
                            "probes": [n for n, p in (("smc", th.smc), ("thermal_pressure", th.tp)) if p is not None]}
    # 0. stop the pause_during_row apps first (this may wait up to pause_min_run_s so they ran long enough since the
    # last row), so the gates below see the machine as the row will: a sleep here can no longer outdate them
    pauser.stop(first=True)
    # 1. idle GPU (and cool enough, rested) before the start
    PHASE[0] = "pre_start"
    t0 = time.time(); reads = []; idle_since = None; base = gpu_clients() or {}; tstate = {}
    win = []          # [(t, {pid: CPU s} or None, system disk bytes or None)] every 2 s; rowguard and its children left out
    last_win = 0.0; quiet = None

    def win_sample():
        rows = procs()
        cpu = None
        if rows is not None:
            mine = {me} | {pid for pid, ppid, _, _, _ in rows if ppid == me}
            cpu = {pid: CPUT[pid] for pid in CPUT if pid not in mine}
        win.append((time.time(), cpu, sys_disk_bytes()))

    def win_rates():
        """CPU (% of one core, all other processes) and disk MB/s over the last IDLE_WINDOW_S; None until it spans it.
        A window whose end samples lack a probe reading is not quiet (probe_failed lists what was missing)."""
        now_t, c1, d1 = win[-1]
        old = [w for w in win if now_t - w[0] >= IDLE_WINDOW_S]
        if not old:
            return None
        t_, c0, d0 = old[-1]
        dt = now_t - t_
        del win[:max(0, win.index(old[-1]))]
        missing = [n for n, v in (("ps", c0), ("ps", c1), ("sys_disk_bytes", d0), ("sys_disk_bytes", d1)) if v is None]
        if missing:
            return {"window_s": round(dt, 1), "probe_failed": sorted(set(missing))}
        per = {pid: c - c0.get(pid, 0.0) for pid, c in c1.items()}  # new pid: all its CPU is inside the window
        top = sorted(((round(100 * v / dt, 1), pid) for pid, v in per.items() if v > 0), reverse=True)[:5]
        cpu = 100 * sum(max(0.0, v) for v in per.values()) / dt
        disk = (d1 - d0) / dt / 1e6
        return {"window_s": round(dt, 1), "cpu_pct_of_core": round(cpu, 1), "disk_mbs": round(disk, 1),
                "top_cpu": [[pid, pct] for pct, pid in top]}
    while True:
        u = gpu_util(); now = time.time(); reads.append([round(now - t0, 1), u])
        cl = gpu_clients()
        gained = {p: (n, (ns - base.get(p, (n, 0))[1]) / 1e6) for p, (n, ns) in (cl or {}).items() if p != me}
        mok, swap, lvl = mem_ok()
        tok, tstate = th.ok(since_last())
        # a probe that could not be read never counts as idle (u None, cl None)
        busy = u is None or u > 0 or cl is None or any(ms > FOREIGN_GPU_MS for _, ms in gained.values()) or \
            not mok or not tok
        if cl is not None:
            base = cl
        if now - last_win >= 2:
            win_sample(); last_win = now
            quiet = win_rates()
            pauser.stop()   # a listed app's process that started while we wait
        sys_quiet = quiet is not None and "probe_failed" not in quiet and quiet["cpu_pct_of_core"] < CPU_IDLE_MAX \
            and quiet["disk_mbs"] < DISK_IDLE_MBS
        if busy:
            idle_since = None
        elif idle_since is None:
            idle_since = now
        if (idle_since is not None and now - idle_since >= GPU_IDLE_S and sys_quiet) or \
                os.environ.get("ROWGUARD_SKIP_IDLE") == "1":
            break  # ROWGUARD_SKIP_IDLE=1: self-test on a desktop Mac only, never in a benchmark driver
        if now - t0 > GPU_IDLE_MAX:
            failed_now = [n for n, bad in (("gpu_util", u is None), ("gpu_clients", cl is None),
                                           ("swap", swap is None), ("mem_pressure", lvl is None),
                                           ("thermal_pressure", tstate.get("thermal_pressure") is None)) if bad]
            failed_now += (quiet or {}).get("probe_failed", [])
            info.update(gpu_idle_wait_s=round(now - t0, 1), gpu_util_pre=reads[-8:],
                        refused=("probe failed: %s" % ", ".join(failed_now)) if failed_now else
                                ("swap %s MB / memory pressure level %s" % (swap, lvl)) if not mok else
                                ("thermal: %s" % tstate) if not tok else
                                "GPU not idle" if busy or idle_since is None else "CPU or disk not idle: %s" % quiet,
                        idle_pre=quiet, probe_failures=failures(),
                        gpu_busy_procs={p: [n, round(ms, 1)] for p, (n, ms) in gained.items() if ms > 0})
            json.dump(info, open(info_path, "w"))
            print(f"rowguard: {info['refused']} for {GPU_IDLE_MAX:.0f} s, row refused", file=sys.stderr)
            sys.exit(75)
        time.sleep(0.5)
    info["gpu_idle_wait_s"] = round(time.time() - t0, 1)
    info["gpu_util_pre"] = reads[-6:]
    info["idle_pre"] = quiet   # CPU and disk of the whole machine over the last window before the start
    info["swap_mb_pre"], info["mem_pressure_level_pre"] = mem_ok()[1:]
    sl = since_last()
    info["thermal_start"] = dict(tstate, since_last_row_s=sl and round(sl, 1))
    info["thermal_start"]["no_reading"] = [k for k in ("gpu_temp_c", "cpu_temp_c") if tstate.get(k) is None]
    for k in info["thermal_start"]["no_reading"]:
        probe_failed(k, "start_record")
    # started hot or throttled (only possible with ROWGUARD_SKIP_IDLE or a probe that changed in the last instant)
    info["contended_thermal"] = tstate.get("thermal_pressure") != "nominal"
    tmax = {"thermal_pressure": tstate.get("thermal_pressure"), "gpu_temp_c": tstate.get("gpu_temp_c")}
    LEVELS = ["nominal", "moderate", "heavy", "trapping", "sleeping"]
    # 2. baselines, right after the gates and right before the start; from here on a failed probe marks the row
    PHASE[0] = "row"
    if _libproc is None:
        probe_failed("proc_pid_rusage")   # no per-process disk bytes: foreign disk I/O cannot be judged
    g0 = gpu_clients(); gmax = {}
    if g0 is None:
        g0 = {}
    procs(); cpu0 = dict(CPUT)    # CPU seconds of every process at the start (foreign verdict = CPU used in the row)
    dio0 = {pid: b for pid in CPUT for b in [disk_bytes(pid)] if b is not None}   # disk bytes at the start
    dio = {}                      # pid -> [cmd, start bytes, last bytes, max MB/s over a DISK_WINDOW_S window]
    dhist = {}                    # pid -> [(t, bytes)] of the last DISK_WINDOW_S + 2 s, only for pids doing I/O
    sys0, swap0 = sys_disk_bytes(), swap_io_bytes()
    resid = []                    # [(t, system bytes - readable pids' bytes - swap bytes)] every 2 s
    seen = {}                     # pid -> [cmd, first CPU s, last CPU s, ps %cpu peak, responsible pid]
    row_start = time.time()       # the row window the job queue's record is sliced to starts here
    try:
        p = subprocess.Popen(cmd, start_new_session=True)
    except Exception:
        pauser.cont()
        raise
    own = {p.pid: [p.pid, " ".join(cmd)[:160], 0.0, 0.0]}
    foreign_cpu, helpers = {}, {}
    excluded = set()   # me, my lockf chain, my own ps/ioreg children
    R = responsible(me)
    ts = time.time(); last_gpu = 0.0

    def scan():
        now = round(time.time() - ts, 1)
        rows = procs()
        if rows is None:
            return   # recorded as a probe failure (the row is contended)
        kids = {}
        for pid, ppid, pgid, cpu, c in rows:
            kids.setdefault(ppid, []).append(pid)
        tree, stack = set(), [p.pid]
        while stack:
            x = stack.pop()
            if x in tree:
                continue
            tree.add(x); stack.extend(kids.get(x, []))
        tree |= {pid for pid, _, pgid, _, _ in rows if pgid == p.pid}
        tree |= set(own)
        parent = {pid: ppid for pid, ppid, _, _, _ in rows}
        chain, x = {me}, me
        while x in parent and x != R and x > 1:
            x = parent[x]; chain.add(x)
        rdesc, stack = set(), [R] if R and R > 1 and R in chain else []
        while stack:
            y = stack.pop()
            if y not in rdesc:
                rdesc.add(y); stack.extend(kids.get(y, []))
        r_exclusive = bool(rdesc) and rdesc <= (tree | chain)
        tn = time.time()
        for pid, ppid, pgid, cpu, c in rows:
            b = disk_bytes(pid)
            if b is not None:
                e = dio.get(pid)
                if e is None or e[0][:60] != c[:60]:   # new pid (all its I/O is in the row) or a reused one
                    e = dio[pid] = [c, dio0.get(pid, 0) if e is None else 0, b, 0.0]
                if b != e[2] or pid in dhist:
                    h = dhist.setdefault(pid, [(tn, e[2])])
                    h.append((tn, b))
                    while len(h) > 2 and tn - h[1][0] >= DISK_WINDOW_S:
                        h.pop(0)
                    if tn - h[0][0] >= DISK_WINDOW_S:
                        e[3] = max(e[3], (b - h[0][1]) / (tn - h[0][0]) / 1e6)
                e[2] = b
            if pid in tree:
                own.setdefault(pid, [pid, c, now, now])[3] = now
            elif pid in chain or pid == os.getppid() or parent.get(pid) == me:
                excluded.add(pid)
            else:
                t = CPUT.get(pid)
                if t is None:
                    continue
                e = seen.get(pid)
                if e is None or e[0][:60] != c[:60]:   # new pid, or a reused one: start from its CPU at first sight
                    e = seen[pid] = [c, cpu0.get(pid, 0.0) if e is None and pid in cpu0 else 0.0, t, 0.0,
                                     responsible(pid)]
                e[2] = t; e[3] = max(e[3], cpu)
                rp = e[4]
                if rp is not None and rp != pid and (rp in tree or (r_exclusive and rp == R)):
                    h = helpers.setdefault(pid, [c[:160], 0.0, rp]); h[1] = max(h[1], cpu)

    def gpu_scan():
        for pid, (n, ns) in (gpu_clients() or {}).items():
            gmax[pid] = (n, max(ns, gmax.get(pid, (n, 0))[1]))

    def disk_scan():   # disk bytes no readable process accounts for (root daemons, the kernel), swap I/O left out
        sd, sw = sys_disk_bytes(), swap_io_bytes()
        if sd is None or sys0 is None or sw is None or swap0 is None:
            return   # a failed read is recorded (the row is contended); a missing baseline was recorded at the start
        attributed = sum(max(0, e[2] - e[1]) for e in dio.values())
        resid.append((time.time(), sd - sys0 - attributed - (sw - swap0)))

    while p.poll() is None:
        scan()
        if time.time() - last_gpu >= 2:
            gpu_scan(); disk_scan(); last_gpu = time.time()
            pauser.stop()   # a listed app's process that started during the row
            t = th.read()
            if t.get("thermal_pressure") is None:
                probe_failed("thermal_pressure", "row_record")   # thermal during the row is a record only
            if t.get("gpu_temp_c") is not None:
                tmax["gpu_temp_c"] = max(tmax.get("gpu_temp_c") or 0, t["gpu_temp_c"])
            if t.get("thermal_pressure") in LEVELS and (tmax.get("thermal_pressure") not in LEVELS or
                    LEVELS.index(t["thermal_pressure"]) > LEVELS.index(tmax["thermal_pressure"])):
                tmax["thermal_pressure"] = t["thermal_pressure"]
        time.sleep(1)
    rc = p.returncode
    gpu_scan()
    scan(); disk_scan()
    # 3. wait for the whole tree: 15 s for leftovers to exit on their own, then SIGTERM to the group and to each
    # leftover, SIGKILL after another 15 s. A recorded pid counts only while it still runs the recorded command (pid reuse).
    scan()
    def leftovers():
        """Own pids still running their recorded command; None when ps failed (then nothing is killed unverified)."""
        rows = procs()
        if rows is None:
            return None
        live = {pid: c for pid, _, _, _, c in rows}
        return [pid for pid, (_, c, _, _) in own.items() if pid != p.pid and live.get(pid, "")[:60] == c[:60]]
    killed, t3 = [], time.time()
    while True:
        alive = leftovers()
        if alive is None:   # ps failed: wait and read again, up to 30 s, without signalling pids we cannot verify
            if time.time() - t3 > 30:
                break
            time.sleep(0.5)
            continue
        if not alive:
            break
        waited = time.time() - t3
        if waited > 30:
            for pid in alive:
                _kill(pid, signal.SIGKILL)
            time.sleep(1)
            break
        if waited > 15 and not killed:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except OSError:
                pass
            for pid in alive:
                _kill(pid, signal.SIGTERM)
            killed.extend(alive)
        time.sleep(0.5)
    info["tree_exit_wait_s"] = round(time.time() - t3, 1)
    row_end = time.time()
    # the job queue record's view of the same window (read before the paused apps continue, so the sample that
    # straddles the row end does not see them wake up)
    if info["queue_job"]:
        info["job_record"] = job_record.for_row(info["queue_job"]["record"], row_start * 1000, row_end * 1000,
                                                copy_to=os.path.splitext(info_path)[0] + ".job-record", clock=time)
    pauser.cont()
    if pauser.paused:
        info["paused_during_row"] = pauser.record()
        info["pause_wait_s"] = pauser.waited_s
    # foreign CPU by measured CPU seconds over the row: a process outside the row's tree is foreign when it used more
    # than CPU_AVG_MAX % of one core on average over the row, or more than CPU_S_MAX CPU seconds in a row shorter than
    # 60 s. ps %CPU is a decaying short-window estimate and overstates short bursts; it is kept in the evidence only.
    dur = max(time.time() - ts, 1e-3)
    evidence = {}
    for pid, (c, t0_, t1_, peak, rp) in seen.items():
        if pid in own or pid in excluded or pid in helpers:
            continue
        used = max(0.0, t1_ - t0_)
        avg = 100 * used / dur
        flag = avg > CPU_AVG_MAX or (dur < 60 and used > CPU_S_MAX)
        if flag or peak >= CPU_MAX or used >= 1.0:
            evidence[str(pid)] = {"cmd": c, "cpu_s": round(used, 2), "avg_pct": round(avg, 2),
                                  "ps_peak_pct": peak, "foreign": flag}
        if flag:
            foreign_cpu[pid] = [c, round(avg, 2), rp, round(used, 2)]
    info["cpu_evidence"] = evidence
    info["foreign_cpu_rule"] = ("CPU seconds over the row: avg > %g %% of one core, or > %g s in a row under 60 s "
                                "(foreign_cpu values: [cmd, avg %%, responsible pid, CPU s])" % (CPU_AVG_MAX, CPU_S_MAX))
    # accumulatedGPUTime is updated lazily (seen: 99 % utilization with no process gaining time for several
    # seconds, then 4.4 s credited at once), so a short foreign job can finish unseen. Second signal: a process that
    # opened a GPU user client during the row (absent from the pre-start snapshot) and is not in the row's tree.
    new_clients = {pid: n for pid, (n, _) in gmax.items() if pid not in g0 and pid not in own and pid != me}
    info["foreign_gpu_clients_new"] = new_clients
    # A new client flags only with evidence of GPU work (system daemons open GPU clients and do nothing): it gained
    # GPU time, or it was gone at the end (a short job whose time may not have been credited before it exited).
    g_end = gpu_clients()
    new_flag = {pid: n for pid, n in new_clients.items()
                if gmax[pid][1] > 0 or (g_end is not None and pid not in g_end)}
    info["foreign_gpu_clients_new_flagged"] = new_flag
    fg = {}
    for pid, (n, ns) in gmax.items():
        if pid in own or pid == me:
            continue
        ms = (ns - g0.get(pid, (n, 0))[1]) / 1e6
        if ms > max(FOREIGN_GPU_MS, 10 * (time.time() - ts)):  # > 50 ms and > 1 % of the row's wall time
            fg[pid] = [n, round(ms, 1)]
    info.update(run_s=round(time.time() - ts, 1), own_procs=list(own.values())[:60], leftovers_killed=killed,
                foreign_cpu={k: v for k, v in foreign_cpu.items()}, foreign_gpu_ms=fg, own_helpers=helpers,
                responsible_pid_api=_resp is not None,
                own_gpu_ms=round(sum((ns - g0.get(pid, (n, 0))[1]) / 1e6 for pid, (n, ns) in gmax.items()
                                     if pid in own), 1))
    info["gpu_attribution"] = "per-process" if info["own_gpu_ms"] > 0 else "unavailable (own GPU time 0)"
    # foreign disk I/O (v6): a readable process outside the row's tree that read + wrote more than DISK_FOREIGN_MB over
    # the row, or more than DISK_FOREIGN_MBS over any DISK_WINDOW_S window; and the same limits for the I/O that no
    # readable process accounts for (other users' processes: root daemons, the kernel; swap I/O is left out and
    # recorded: the memory gate starts every row with clean swap, so swap during the row is the row's own).
    foreign_disk, disk_ev = {}, {}
    for pid, (c, b0, b1, mx) in dio.items():
        if pid in own or pid in excluded or pid == me:
            continue
        mb = (b1 - b0) / 1e6
        flag = mb > DISK_FOREIGN_MB or mx > DISK_FOREIGN_MBS
        if flag or mb >= 20:
            disk_ev[str(pid)] = {"cmd": c, "mb": round(mb, 1), "max_mbs": round(mx, 1), "foreign": flag,
                                 "helper": pid in helpers}
        if flag and pid not in helpers:
            foreign_disk[pid] = [c, round(mb, 1), round(mx, 1)]
    own_mb = sum(max(0, b1 - b0) for pid, (c, b0, b1, mx) in dio.items() if pid in own) / 1e6
    un_mb = resid[-1][1] / 1e6 if resid else None
    un_mx = 0.0
    for i, (t1, r1) in enumerate(resid):
        for t0w, r0 in reversed(resid[:i]):
            if t1 - t0w >= DISK_WINDOW_S:
                un_mx = max(un_mx, (r1 - r0) / (t1 - t0w) / 1e6)
                break
    un_lim = DISK_FOREIGN_MB + DISK_UNATTR_ALLOW_MBS * (time.time() - ts)
    un_flag = un_mb is not None and (un_mb > un_lim or un_mx > DISK_FOREIGN_MBS)
    sw1, sd1 = swap_io_bytes(), sys_disk_bytes()
    info.update(disk_evidence=disk_ev, foreign_disk=foreign_disk, own_disk_mb=round(own_mb, 1),
                disk_unattributed={"mb": un_mb and round(un_mb, 1), "max_mbs": round(un_mx, 1), "flag": un_flag,
                                   "limit_mb": round(un_lim, 1),
                                   "swap_io_mb": round((sw1 - swap0) / 1e6, 1) if None not in (sw1, swap0) else None,
                                   "system_mb": round((sd1 - sys0) / 1e6, 1) if None not in (sd1, sys0) else None},
                contended_disk=bool(foreign_disk) or un_flag)
    # failed probes fail closed: any failure from the baselines to the end of the row marks the row
    info["probe_failures"] = failures()
    info["contended_probe"] = bool(failures(("row",)))
    info["contended_pid_rule"] = bool(foreign_cpu or fg or new_flag or foreign_disk or un_flag or info["contended_probe"])
    info["thermal_max_during"] = tmax
    # v8: the row's verdict. rowguard's own measurement, OR the job queue record's window when there is one; the
    # record can add contention, never remove it, and a record that is missing, malformed or does not cover the
    # window adds nothing (its job_record.error says why).
    info["contended_rowguard"] = bool(info["contended_pid_rule"] or info["contended_thermal"])
    info["contended_job_record"] = bool((info.get("job_record") or {}).get("contended"))
    info["contended"] = info["contended_rowguard"] or info["contended_job_record"]
    json.dump(info, open(info_path, "w"))
    try:
        open(last_file, "w").write(str(time.time()))  # the REST_S clock starts when the row's tree is gone
    except OSError:
        pass
    sys.exit(rc)


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _kill(pid, sig):
    try:
        os.kill(pid, sig)
        return True
    except OSError:
        return False


if __name__ == "__main__":
    main()
