#!/usr/bin/env python3
"""Sample a Mac's state while a benchmark runs, so every result says what else the machine was doing.

  machine_state.py sample OUT.jsonl [--interval 5] [--until-pid PID] [--label TEXT]
      First line: host facts (model id, chip, CPU and GPU core counts, memory, GPU wired limit, macOS, uptime; the
      host name only with MACHINE_STATE_HOSTNAME=1).
      Then every --interval s: load average, memory pressure free %, swap, wired and compressed GB, GPU device and
      renderer utilisation % and GPU memory in use (ioreg, no sudo), thermal/performance warnings (pmset), disk MB/s
      (iostat), and the top 6 processes by CPU with their full command lines (so OUT.jsonl is a local file, not one
      to publish). Stops when --until-pid exits (or on SIGTERM/SIGINT).
  machine_state.py summary OUT.jsonl [--ignore REGEX] [--full-cmd]
      One JSON line: duration, max load, min memory free %, max swap, mean/max GPU %, max disk MB/s, any thermal
      warning, and every process that is not ours (--ignore matches our own full command lines) and used >= 20% CPU
      in any sample: the contention a result has to be read with. Processes are named by program only (`mds_stores`,
      `python3 script.py`), without paths or arguments, unless --full-cmd. This summary goes into published rows.

Limits: only the 6 busiest processes of each 5 s sample are seen, so short bursts between samples and GPU or disk
work by other processes that uses little CPU are not detected. GPU % is the whole GPU, the benchmark included.

Python 3.9+ standard library only (macOS's /usr/bin/python3 is 3.9).
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time


def sh(cmd, timeout=10):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return ""


def host_facts(label):
    f = {"kind": "host", "t": time.time(), "label": label,
            "chip": sh("sysctl -n machdep.cpu.brand_string").strip(),
            "model_id": sh("sysctl -n hw.model").strip(),
            # perflevel names differ by chip: Performance/Efficiency on M4, Super/Performance on M5
            "cpu_cores": " + ".join(f'{sh(f"sysctl -n hw.perflevel{i}.physicalcpu").strip()} {sh(f"sysctl -n hw.perflevel{i}.name").strip()}'
                                    for i in (0, 1) if sh(f"sysctl -n hw.perflevel{i}.physicalcpu").strip()),
            "gpu_cores": (re.search(r'"gpu-core-count"\s*=\s*(\d+)', sh("ioreg -rc AGXAccelerator -d 1")) or [None, ""])[1],
            "gpu_wired_limit_mb": sh("sysctl -n iogpu.wired_limit_mb").strip(),
            "mem_gb": round(int(sh("sysctl -n hw.memsize") or 0) / 2**30, 1),
            "macos": sh("sw_vers -productVersion").strip(), "uptime": sh("uptime").strip()}
    if os.environ.get("MACHINE_STATE_HOSTNAME") == "1":
        f["host"] = sh("scutil --get LocalHostName").strip()
    return f


def describe(f):
    """One-line hardware description for a row's `machine` field, without the host name."""
    return (f"{f['model_id']}, {f['chip']} ({f['cpu_cores']} CPU cores, {f['gpu_cores']}-core GPU), {f['mem_gb']:g} GB, "
            f"macOS {f['macos']}, iogpu.wired_limit_mb={f['gpu_wired_limit_mb']}")


def short_cmd(cmd):
    """Program name without path or arguments; for an interpreter, also its script or module name."""
    w = cmd.split()
    if not w:
        return cmd
    name = os.path.basename(w[0])
    if re.match(r"(python|bash|sh|zsh|node|perl|ruby)[\d.]*$", name):
        rest = [x for x in w[1:] if not x.startswith("-")]
        if rest:
            name += " " + os.path.basename(rest[0])
    return name


def vm():
    out = sh("vm_stat")
    ps = int(re.search(r"page size of (\d+)", out).group(1)) if "page size" in out else 16384
    def pages(name):
        m = re.search(name + r":\s+(\d+)", out)
        return int(m.group(1)) * ps / 1e9 if m else None
    return {"wired_gb": pages("Pages wired down"), "compressed_gb": pages("Pages occupied by compressor"),
            "free_gb": pages("Pages free")}


def sample():
    s = {"kind": "sample", "t": round(time.time(), 1)}
    s["load"] = [float(x) for x in sh("sysctl -n vm.loadavg").strip("{} \n").split()[:3]]
    m = re.search(r"free percentage:\s*(\d+)", sh("memory_pressure"))
    s["mem_free_pct"] = int(m.group(1)) if m else None
    m = re.search(r"used = ([\d.]+)M", sh("sysctl vm.swapusage"))
    s["swap_mb"] = float(m.group(1)) if m else None
    s.update({k: round(v, 2) for k, v in vm().items() if v is not None})
    io = sh("ioreg -r -d 1 -c IOAccelerator")
    for key, name in (("gpu_pct", "Device Utilization %"), ("gpu_renderer_pct", "Renderer Utilization %"),
                      ("gpu_mem_gb", "In use system memory")):
        m = re.search(r'"%s"=(\d+)' % re.escape(name), io)
        if m:
            s[key] = int(m.group(1)) if key != "gpu_mem_gb" else round(int(m.group(1)) / 1e9, 2)
    th = sh("pmset -g therm")
    s["thermal_warning"] = [l.strip() for l in th.splitlines() if "level" in l and "No " not in l] or None
    rows = sh("iostat -d -c 2 -w 1", timeout=5).strip().splitlines()
    if rows:  # last row: KB/t tps MB/s per disk; sum the MB/s columns
        nums = rows[-1].split()
        s["disk_mb_s"] = round(sum(float(nums[i]) for i in range(2, len(nums), 3)), 1)
    procs = []
    for l in sh("ps -Ao pid=,pcpu=,rss=,command= -r").splitlines()[:6]:
        f = l.split(None, 3)
        if len(f) == 4:
            procs.append({"pid": int(f[0]), "cpu": float(f[1]), "rss_gb": round(int(f[2]) / 2**20, 2), "cmd": f[3][:160]})
    s["top"] = procs
    return s


def do_sample(a):
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    with open(a.out, "a") as f:
        f.write(json.dumps(host_facts(a.label)) + "\n")
        while not stop:
            if a.until_pid:
                try:
                    os.kill(a.until_pid, 0)
                except OSError:
                    break
            f.write(json.dumps(sample()) + "\n")
            f.flush()
            for _ in range(int(a.interval * 10)):
                if stop:
                    break
                time.sleep(0.1)


def do_summary(a):
    rows = [json.loads(l) for l in open(a.out)]
    ss = [r for r in rows if r["kind"] == "sample"]
    if not ss:
        print(json.dumps({"samples": 0}))
        return
    ign = re.compile(a.ignore) if a.ignore else None
    own = re.compile(r"machine_state\.py|ps -Ao|iostat|ioreg|memory_pressure|vm_stat|WindowServer|kernel_task")
    foreign = {}
    for s in ss:
        for p in s.get("top", []):
            if p["cpu"] >= 20 and not own.search(p["cmd"]) and not (ign and ign.search(p["cmd"])):
                k = p["cmd"][:100] if a.full_cmd else short_cmd(p["cmd"])
                foreign[k] = max(foreign.get(k, 0), p["cpu"])
    g = [s["gpu_pct"] for s in ss if "gpu_pct" in s]
    out = {"samples": len(ss), "duration_s": round(ss[-1]["t"] - ss[0]["t"]),
           "load1_max": max(s["load"][0] for s in ss),
           "mem_free_pct_min": min((s["mem_free_pct"] for s in ss if s.get("mem_free_pct") is not None), default=None),
           "swap_mb_max": max((s["swap_mb"] for s in ss if s.get("swap_mb") is not None), default=None),
           "gpu_pct_mean": round(sum(g) / len(g), 1) if g else None, "gpu_pct_max": max(g) if g else None,
           "disk_mb_s_max": max((s.get("disk_mb_s", 0) for s in ss), default=None),
           "thermal_warning": sorted({w for s in ss for w in (s.get("thermal_warning") or [])}) or None,
           "foreign_procs_cpu_ge20": foreign or None}
    print(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample"); p.add_argument("out"); p.add_argument("--interval", type=float, default=5)
    p.add_argument("--until-pid", type=int); p.add_argument("--label", default="")
    p = sub.add_parser("summary"); p.add_argument("out"); p.add_argument("--ignore")
    p.add_argument("--full-cmd", action="store_true", help="name processes by full command line (may hold paths)")
    a = ap.parse_args()
    do_sample(a) if a.cmd == "sample" else do_summary(a)


if __name__ == "__main__":
    sys.exit(main())
