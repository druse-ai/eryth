#!/usr/bin/env python3
"""Run one benchmark row (normally `tools/bench.sh ...`) inside the GPU lock, and judge whether anything else on the
machine competed with it by process id and measured CPU and GPU time, never by process name or a %CPU peak.

  rowguard.py INFO_JSON CMD...      run CMD as one row (under `lockf -k <gpu lock>`); exit code of CMD, 75 = refused
  rowguard.py --cont-leftovers      continue (SIGCONT) apps a killed rowguard left stopped (see pause_during_row)

Why: a name-based ignore list let another job of the same engine pass as "ours", and ps %CPU (a decaying
short-window estimate) flagged rows for system daemons that used well under 1 % of a core over the row.

1. Before CMD starts (inside the lock), rowguard waits up to GPU_IDLE_MAX (600) s for:
   - memory: swap used <= SWAP_MAX_MB (2048) and kern.memorystatus_vm_pressure_level 1 (ALLOW_SWAP=1 skips this);
   - an idle GPU: ioreg IOAccelerator "Device Utilization %" reads 0 for GPU_IDLE_S (3) s in a row and no process
     gains GPU time (per-process accumulatedGPUTime of every AGXDeviceUserClient) meanwhile;
   - thermal state: macOS thermal pressure nominal; and, when rowguard.conf (next to this script) sets them, rest_s
     seconds since the previous row on this machine ended or the hottest GPU sensor below gpu_temp_max C. Laptops
     throttle when rows run back to back, so give them e.g. {"rest_s": 60, "gpu_temp_max": 60}.
   If any condition still fails at the end, the row is refused: exit 75, nothing run (callers retry).
2. CMD runs in its own session and process group. Every second the
   process table is read. The row's own processes are CMD's pid, its descendants and its process group.
   - Foreign CPU: a process outside the row's tree is foreign when the CPU seconds it used during the row (ps TIME,
     cumulative, read at the start and every second) average more than CPU_AVG_MAX (5) % of one core, or exceed
     CPU_S_MAX (3) s in a row shorter than 60 s. The ps %CPU peak is kept per pid in cpu_evidence, as a record only.
   - Foreign GPU: a process outside the tree that gains more than FOREIGN_GPU_MS (50) ms of GPU time and more than
     1 % of the row's wall time; or one that opens a GPU client during the row and either gains GPU time or exits
     before the row ends (per-process GPU time is credited lazily, so a short job can finish unseen). A new client
     still alive with no GPU time is only recorded.
   - Helpers: a system helper (e.g. MTLCompilerService compiling the row's shaders) whose macOS "responsible pid"
     (responsibility_get_pid_responsible_for_pid) is one of the row's pids, or is rowguard's own responsible pid while
     everything under that pid is rowguard's chain or the row, works for the row: own_helpers, not foreign. Under
     ssh + nohup this is exact; in a GUI terminal the responsible pid is the terminal app, and helpers stay foreign.
3. After CMD exits, leftovers of the process group get SIGTERM (SIGKILL after 30 s), and rowguard waits until every
   recorded own pid has exited, so the lock is held until the row's whole process tree is gone.

pause_during_row (rowguard.conf, optional): executable path prefixes under /Applications of desktop apps to stop
(SIGSTOP) right before the row and continue (SIGCONT) right after its tree has exited, e.g. a chat app that wakes up
often. The apps then run at least pause_min_run_s (20) s between two rows. They are always continued: on normal exit,
on an exception, and on SIGTERM/SIGINT/SIGHUP. A SIGKILLed rowguard cannot continue them, so every rowguard start
first continues any stopped process under the prefixes and any pid left in ~/.cache/rowguard.paused; run
`rowguard.py --cont-leftovers` to do the same by hand. System daemons are never paused.

INFO_JSON gets: rule, gpu_idle_wait_s, gpu_util_pre, swap_mb_pre, mem_pressure_level_pre, thermal_start,
thermal_max_during, contended_thermal, own_procs, own_helpers, cpu_evidence {pid: cmd, cpu_s, avg_pct, ps_peak_pct,
foreign}, foreign_cpu {pid: [cmd, avg %, responsible pid, CPU s]}, foreign_gpu_ms, foreign_gpu_clients_new(_flagged),
own_gpu_ms, gpu_attribution, paused_during_row, leftovers_killed, contended_pid_rule. A row is contended when
contended_pid_rule (foreign CPU or GPU) or contended_thermal (started above nominal pressure) is true; callers redo it.
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
import ctypes

try:
    _resp = ctypes.CDLL(None).responsibility_get_pid_responsible_for_pid
    _resp.restype, _resp.argtypes = ctypes.c_int, [ctypes.c_int]
except (AttributeError, OSError):
    _resp = None


def responsible(pid):
    try:
        return _resp(pid) if _resp else None
    except Exception:
        return None

GPU_IDLE_S = float(os.environ.get("GPU_IDLE_S", 3))
GPU_IDLE_MAX = float(os.environ.get("GPU_IDLE_MAX", 600))
CPU_MAX = float(os.environ.get("CPU_MAX", 20))  # ps %CPU peak kept as evidence (record only)
FOREIGN_GPU_MS = float(os.environ.get("FOREIGN_GPU_MS", 50))


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return ""


def gpu_util():
    m = re.search(r'"Device Utilization %"=(\d+)', sh("ioreg -r -d 1 -c IOAccelerator"))
    return int(m.group(1)) if m else None


def gpu_clients():
    """{pid: (name, accumulated GPU ns)} summed over a process's AGX user clients."""
    out, cur = {}, 0
    for line in sh("ioreg -l -w0 -r -c AGXDeviceUserClient").splitlines():
        if '"AppUsage"' in line:
            cur = sum(int(x) for x in re.findall(r'"accumulatedGPUTime"=(\d+)', line))
        m = re.search(r'"IOUserClientCreator" = "pid (\d+), ([^"]*)"', line)
        if m:
            pid = int(m.group(1))
            name, ns = out.get(pid, (m.group(2), 0))
            out[pid] = (name, ns + cur)
            cur = 0
    return out


SWAP_MAX_MB = float(os.environ.get("SWAP_MAX_MB", 2048))


def mem_ok():
    """(ok, swap used MB, kern.memorystatus_vm_pressure_level): swap <= SWAP_MAX_MB and pressure 1 (normal)."""
    m = re.search(r"used = ([\d.]+)M", sh("sysctl vm.swapusage"))
    swap = float(m.group(1)) if m else None
    try:
        lvl = int(sh("sysctl -n kern.memorystatus_vm_pressure_level").strip())
    except ValueError:
        lvl = None
    ok = os.environ.get("ALLOW_SWAP") == "1" or (swap is not None and swap <= SWAP_MAX_MB and lvl == 1)
    return ok, swap, lvl


CPUT = {}   # pid -> cumulative CPU seconds at the last procs() call


def parse_time(t):
    sec = 0.0
    for part in t.split(":"):
        sec = sec * 60 + float(part)
    return sec


def procs():
    """[(pid, ppid, pgid, pcpu, command)]; also refreshes CPUT (ps TIME, cumulative CPU seconds per pid)"""
    rows = []
    CPUT.clear()
    for line in sh("ps -Ao pid=,ppid=,pgid=,pcpu=,time=,command=").splitlines():
        f = line.split(None, 5)
        if len(f) == 6:
            try:
                rows.append((int(f[0]), int(f[1]), int(f[2]), float(f[3]), f[5][:160]))
                CPUT[int(f[0])] = parse_time(f[4])
            except ValueError:
                pass
    return rows


HERE = os.path.dirname(os.path.abspath(__file__))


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
        press_ok = t["thermal_pressure"] in (None, "nominal")
        # an absent GPU reading (power-gated sensors read ~0 and are dropped) never counts as cool: then only rest counts
        cool = self.gpu_temp_max > 0 and t["gpu_temp_c"] is not None and t["gpu_temp_c"] < self.gpu_temp_max
        rested = since_last is None or since_last >= self.rest_s
        return press_ok and (rested or cool), t


def by_exe(prefixes):
    """[(pid, stat, exe)] of processes whose executable path starts with one of prefixes (ps comm = full path)."""
    out = []
    if not prefixes:
        return out
    for line in sh("ps -axo pid=,stat=,comm=").splitlines():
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


def main():
    if sys.argv[1:] == ["--cont-leftovers"]:
        return cont_leftovers()
    if len(sys.argv) < 3:
        sys.exit("usage: rowguard.py INFO_JSON CMD... | rowguard.py --cont-leftovers")
    info_path, cmd = sys.argv[1], sys.argv[2:]
    me = os.getpid()
    info = {"rule": "rowguard v5 (pid tree, responsible-pid helpers, thermal gate, pause list, foreign CPU by CPU seconds)",
            "cpu_avg_max": CPU_AVG_MAX, "cpu_s_max": CPU_S_MAX, "foreign_gpu_ms_min": FOREIGN_GPU_MS}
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
    # one file per user, so the rest counts from the last row of any driver on this machine
    last_file = os.path.expanduser("~/.cache/rowguard.last_row_end")
    def since_last():
        try:
            return time.time() - os.path.getmtime(last_file)
        except OSError:
            return None
    info["thermal_gate"] = {"rest_s": th.rest_s, "gpu_temp_max": th.gpu_temp_max,
                            "probes": [n for n, p in (("smc", th.smc), ("thermal_pressure", th.tp)) if p is not None]}
    # 1. idle GPU (and cool enough, rested) before the start
    t0 = time.time(); reads = []; idle_since = None; base = gpu_clients(); tstate = {}
    while True:
        u = gpu_util(); now = time.time(); reads.append([round(now - t0, 1), u])
        cl = gpu_clients()
        gained = {p: (n, (ns - base.get(p, (n, 0))[1]) / 1e6) for p, (n, ns) in cl.items() if p != me}
        mok, swap, lvl = mem_ok()
        tok, tstate = th.ok(since_last())
        busy = (u or 0) > 0 or any(ms > FOREIGN_GPU_MS for _, ms in gained.values()) or not mok or not tok
        base = cl
        if busy:
            idle_since = None
        elif idle_since is None:
            idle_since = now
        if (idle_since is not None and now - idle_since >= GPU_IDLE_S) or os.environ.get("ROWGUARD_SKIP_IDLE") == "1":
            break  # ROWGUARD_SKIP_IDLE=1: self-test on a desktop Mac only, never in a benchmark driver
        if now - t0 > GPU_IDLE_MAX:
            info.update(gpu_idle_wait_s=round(now - t0, 1), gpu_util_pre=reads[-8:],
                        refused=("swap %s MB / memory pressure level %s" % (swap, lvl)) if not mok else
                                ("thermal: %s" % tstate) if not tok else "GPU not idle",
                        gpu_busy_procs={p: [n, round(ms, 1)] for p, (n, ms) in gained.items() if ms > 0})
            json.dump(info, open(info_path, "w"))
            print(f"rowguard: {info['refused']} for {GPU_IDLE_MAX:.0f} s, row refused", file=sys.stderr)
            sys.exit(75)
        time.sleep(0.5)
    info["gpu_idle_wait_s"] = round(time.time() - t0, 1)
    info["gpu_util_pre"] = reads[-6:]
    info["swap_mb_pre"], info["mem_pressure_level_pre"] = mem_ok()[1:]
    sl = since_last()
    info["thermal_start"] = dict(tstate, since_last_row_s=sl and round(sl, 1))
    # started hot or throttled (only possible with ROWGUARD_SKIP_IDLE or a probe that changed in the last instant)
    info["contended_thermal"] = tstate.get("thermal_pressure") not in (None, "nominal")
    tmax = {"thermal_pressure": tstate.get("thermal_pressure"), "gpu_temp_c": tstate.get("gpu_temp_c")}
    LEVELS = ["nominal", "moderate", "heavy", "trapping", "sleeping"]
    # 2. run, tracking the tree
    g0 = gpu_clients(); gmax = {}
    pauser.stop(first=True)
    procs(); cpu0 = dict(CPUT)    # CPU seconds of every process at the start (foreign verdict = CPU used in the row)
    seen = {}                     # pid -> [cmd, first CPU s, last CPU s, ps %cpu peak, responsible pid]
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
        for pid, ppid, pgid, cpu, c in rows:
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
        for pid, (n, ns) in gpu_clients().items():
            gmax[pid] = (n, max(ns, gmax.get(pid, (n, 0))[1]))

    while p.poll() is None:
        scan()
        if time.time() - last_gpu >= 2:
            gpu_scan(); last_gpu = time.time()
            pauser.stop()   # a listed app's process that started during the row
            t = th.read()
            if t.get("gpu_temp_c") is not None:
                tmax["gpu_temp_c"] = max(tmax.get("gpu_temp_c") or 0, t["gpu_temp_c"])
            if t.get("thermal_pressure") in LEVELS and (tmax.get("thermal_pressure") not in LEVELS or
                    LEVELS.index(t["thermal_pressure"]) > LEVELS.index(tmax["thermal_pressure"])):
                tmax["thermal_pressure"] = t["thermal_pressure"]
        time.sleep(1)
    rc = p.returncode
    gpu_scan()
    # 3. wait for the whole tree: 15 s for leftovers to exit on their own, then SIGTERM to the group and to each
    # leftover, SIGKILL after another 15 s. A recorded pid counts only while it still runs the recorded command (pid reuse).
    scan()
    def leftovers():
        live = {pid: c for pid, _, _, _, c in procs()}
        return [pid for pid, (_, c, _, _) in own.items() if pid != p.pid and live.get(pid, "")[:60] == c[:60]]
    killed, t3 = [], time.time()
    while True:
        alive = leftovers()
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
    new_flag = {pid: n for pid, n in new_clients.items() if gmax[pid][1] > 0 or pid not in g_end}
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
    info["contended_pid_rule"] = bool(foreign_cpu or fg or new_flag)
    info["thermal_max_during"] = tmax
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
