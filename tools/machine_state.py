#!/usr/bin/env python3
"""Sample a Mac's state while a benchmark runs, so every result says what else the machine was doing.

  machine_state.py sample OUT.jsonl [--interval 5] [--until-pid PID] [--label TEXT]
      First line: host facts (model id, chip, CPU and GPU core counts, memory, GPU wired limit, macOS, uptime; the
      host name only with MACHINE_STATE_HOSTNAME=1), the power source (mains/battery/ups) and the adapter's rated
      watts, plus `probes`: which temperature/power probes opened on this machine (or why not).
      Then every --interval s: load average, memory pressure free %, swap, wired and compressed GB, GPU device and
      renderer utilisation % and GPU memory in use (ioreg, no sudo), thermal/performance warnings (pmset), disk MB/s
      (iostat), and the top 6 processes by CPU with their full command lines (so OUT.jsonl is a local file, not one
      to publish). Stops when --until-pid exits (or on SIGTERM/SIGINT).
      Temperatures and power, every field optional (absent when its probe is not available; none needs sudo):
        cpu_temp_c, gpu_temp_c   hottest SMC CPU (Tp*/Te*) and GPU (Tg*) sensor, C (gpu absent while the GPU is
                                 power-gated: its sensors then read ~0)
        pmu_temp_c, ssd_temp_c   IOKit HID: hottest power-management-IC die point ("PMU tdie*") and the SSD (NAND), C
        fan_rpm                  list, one per fan (SMC F<n>Ac); absent on fanless Macs
        thermal_pressure         nominal / moderate / heavy / trapping / sleeping (notify key, what macOS throttles on)
        power_w, dc_in_w         SMC system total power (PSTR) and DC input from the adapter (PDTR, charging included), W
        on_battery, battery_pct, battery_charging   laptops (ioreg AppleSmartBattery, read every 60 s)
        ambient_c, ambient_src, ambient_age_s       air temperature where the Mac stands, from the JSON endpoint(s)
                                                    in MACHINE_STATE_AMBIENT_URL (none by default), every 60 s
        wall_w, wall_w_age_s     this machine's wall watts from the same endpoint, if it lists them (fetched every
                                 60 s: a 60 s average lags power_w by up to 2 minutes)
        sampler_cpu_ms           CPU (ours and our child commands') that this sample cost
  machine_state.py summary OUT.jsonl [--ignore REGEX] [--full-cmd]
      One JSON line: duration, max load, min memory free %, max swap, mean/max GPU %, max disk MB/s, any thermal
      warning, and every process that is not ours (--ignore matches our own full command lines) and used >= 20% CPU
      in any sample: the contention a result has to be read with. Processes are named by program only (`mds_stores`,
      `python3 script.py`), without paths or arguments, unless --full-cmd. This summary goes into published rows.
      Then (new keys; null when the samples lack them):
      thermal_power {field: {min, mean, max, n}} for the temperature/power fields above, thermal_pressure_max,
      thermal_pressure_not_nominal_samples, on_battery_samples, ambient_src, and energy_j / energy_wall_j (J,
      trapezoid over the samples, with the seconds covered) for tokens per joule.

Limits: only the 6 busiest processes of each 5 s sample are seen, so short bursts between samples and GPU or disk
work by other processes that uses little CPU are not detected. GPU % is the whole GPU, the benchmark included.

Python 3.9+ standard library only (macOS's /usr/bin/python3 is 3.9). Temperatures and power come through ctypes
(IOKit, CoreFoundation, libSystem) in this process: nothing compiled, nothing installed, no sudo, no prompts.
"""
import argparse
import json
import os
import re
import resource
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
            "macos": sh("sw_vers -productVersion").strip(), "uptime": sh("uptime").strip(),
            "power_source": power_source(), **adapter()}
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


# ---- temperatures, fans and power: no sudo, nothing installed (stdlib ctypes and stock tools) ----------------------
# Every probe is optional: one that fails to open is skipped for the run, one that fails to read gives no field.

THERMAL_LEVELS = ["nominal", "moderate", "heavy", "trapping", "sleeping"]  # OSThermalNotification.h order

# Ambient air and per-machine wall watts: JSON endpoints on your LAN, set in MACHINE_STATE_AMBIENT_URL
# (comma-separated, tried in order, fetched every 60 s in a thread). No default: without it there is no ambient_c.
# Accepted replies: {"air_c": C, "lines": [{"n": machine, "w": watts, "live": bool}]}, an Awair Element Local API
# reply {"temp": C}, or {"air": {"t": C}}. wall_w is taken from the line whose n is MACHINE_STATE_POWER_NAME
# (default: the short host name; the name is only recorded with MACHINE_STATE_HOSTNAME=1).
AMBIENT_EVERY_S = 60


def ambient_sources():
    """[(url, label)]; the label (url1, url2, ...) is what samples record, so rows never carry the URL."""
    urls = [u.strip() for u in os.environ.get("MACHINE_STATE_AMBIENT_URL", "").split(",") if u.strip()]
    return [(u, "url%d" % (i + 1)) for i, u in enumerate(urls)]


def power_source():
    """mains / battery / ups from `pmset -g ps` (None if it says nothing)."""
    m = re.search(r"drawing from '([^']+)'", sh("pmset -g ps", timeout=5))
    return {"AC Power": "mains", "Battery Power": "battery", "UPS Power": "ups"}.get(m.group(1), m.group(1)) if m else None


def battery():
    """Laptop battery state from ioreg AppleSmartBattery (refreshed by macOS about once a minute); {} without one."""
    out = sh("ioreg -rn AppleSmartBattery", timeout=5)
    if '"BatteryInstalled" = Yes' not in out:
        return {}
    r = {}
    m = re.search(r'"ExternalConnected" = (Yes|No)', out)
    if m:
        r["on_battery"] = m.group(1) == "No"
    m = re.search(r'^\s*"CurrentCapacity" = (\d+)', out, re.M)  # percent on Apple silicon
    if m:
        r["battery_pct"] = int(m.group(1))
    r["battery_charging"] = '"IsCharging" = Yes' in out
    return r


class Battery:
    """battery() cached for 60 s: ioreg costs 15-65 ms CPU and macOS refreshes these values only about once a minute
    (SMC dc_in_w drops to 0 at once when the adapter is pulled)."""

    def __init__(self):
        self.t, self.last = 0.0, {}

    def sample(self):
        if time.time() - self.t >= 60:
            self.t, self.last = time.time(), battery()
        return self.last


def adapter():
    """Rated watts and name of the connected power adapter (laptops), for the host line."""
    out = sh("ioreg -rn AppleSmartBattery", timeout=5)
    m = re.search(r'"AdapterDetails" = \{([^}]*)\}', out)
    if not m:
        return {}
    w = re.search(r'"Watts"=(\d+)', m.group(1))
    n = re.search(r'"Name"="([^"]*)"', m.group(1))
    return {"adapter_w": int(w.group(1)) if w else None, "adapter": n.group(1) if n else None}


class SMC:
    """Read-only SMC access through the AppleSMC IOKit user client (works without root on Apple silicon).
    Key families follow the convention used by Stats/macmon (Apple does not document them): Tp*/Te* = CPU
    performance/efficiency core sensors, Tg* = GPU sensors, F<n>Ac = fan n actual RPM, PSTR = system total power W,
    PDTR = DC input power W (adapter, charging included; 0 on battery). The key list is enumerated once at start."""
    TEMP = {"cpu_temp_c": ("Tp", "Te"), "gpu_temp_c": ("Tg",)}

    def __init__(self):
        import ctypes
        import ctypes.util
        import struct
        self.ct, self.st = ctypes, struct
        u32 = ctypes.c_uint32

        class Vers(ctypes.Structure):
            _fields_ = [("major", ctypes.c_ubyte), ("minor", ctypes.c_ubyte), ("build", ctypes.c_ubyte),
                        ("res", ctypes.c_ubyte), ("release", ctypes.c_uint16)]

        class PLimit(ctypes.Structure):
            _fields_ = [("version", ctypes.c_uint16), ("length", ctypes.c_uint16), ("cpu", u32), ("gpu", u32),
                        ("mem", u32)]

        class KeyInfo(ctypes.Structure):
            _fields_ = [("size", u32), ("type", u32), ("attr", ctypes.c_ubyte)]

        class KeyData(ctypes.Structure):  # SMCKeyData_t, 80 bytes
            _fields_ = [("key", u32), ("vers", Vers), ("plimit", PLimit), ("info", KeyInfo), ("result", ctypes.c_ubyte),
                        ("status", ctypes.c_ubyte), ("data8", ctypes.c_ubyte), ("data32", u32),
                        ("bytes", ctypes.c_ubyte * 32)]
        assert ctypes.sizeof(KeyData) == 80
        self.KeyData = KeyData
        iok = ctypes.CDLL(ctypes.util.find_library("IOKit"))
        iok.IOServiceMatching.restype = ctypes.c_void_p
        iok.IOServiceMatching.argtypes = [ctypes.c_char_p]
        iok.IOServiceGetMatchingService.restype = u32
        iok.IOServiceGetMatchingService.argtypes = [u32, ctypes.c_void_p]
        iok.IOServiceOpen.argtypes = [u32, u32, u32, ctypes.POINTER(u32)]
        iok.IOConnectCallStructMethod.argtypes = [u32, u32, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                                  ctypes.POINTER(ctypes.c_size_t)]
        self.iok = iok
        svc = iok.IOServiceGetMatchingService(0, iok.IOServiceMatching(b"AppleSMC"))
        self.conn = u32()
        if not svc or iok.IOServiceOpen(svc, u32.in_dll(ctypes.CDLL(None), "mach_task_self_"), 0,
                                        ctypes.byref(self.conn)):
            raise OSError("AppleSMC not available")
        n = self.read("#KEY") or 0
        keys = []
        for i in range(n):
            o = self.call(data8=8, data32=i)
            if o is not None and not o.result:
                keys.append(struct.pack(">I", o.key).decode("latin1"))
        want = [k for k in keys if k[:2] in ("Tp", "Te", "Tg") or re.match(r"F\dAc$", k) or k in ("PSTR", "PDTR")]
        self.info = {k: self.key_info(k) for k in want}
        self.info = {k: v for k, v in self.info.items() if v and v[1] in ("flt ", "fpe2", "sp78", "ui16")}

    def call(self, key=0, data8=0, data32=0, size=0):
        i, o = self.KeyData(), self.KeyData()
        i.key, i.data8, i.data32, i.info.size = key, data8, data32, size
        n = self.ct.c_size_t(80)
        kr = self.iok.IOConnectCallStructMethod(self.conn, 2, self.ct.byref(i), 80, self.ct.byref(o), self.ct.byref(n))
        return None if kr else o

    def key_info(self, k):
        o = self.call(self.st.unpack(">I", k.encode())[0], data8=9)
        return (o.info.size, self.st.pack(">I", o.info.type).decode("latin1")) if o is not None and not o.result else None

    def read(self, k, info=None):
        info = info or self.key_info(k)
        if not info:
            return None
        o = self.call(self.st.unpack(">I", k.encode())[0], data8=5, size=info[0])
        if o is None or o.result:
            return None
        b, t = bytes(o.bytes[:info[0]]), info[1]
        if t == "flt " and len(b) == 4:
            return self.st.unpack("<f", b)[0]
        if t == "fpe2" and len(b) == 2:
            return self.st.unpack(">H", b)[0] / 4
        if t == "sp78" and len(b) == 2:
            return self.st.unpack(">h", b)[0] / 256
        if t in ("ui16", "ui32") and len(b) in (2, 4):
            return self.st.unpack(">H" if len(b) == 2 else ">I", b)[0]
        return None

    def describe(self):
        return {f: sum(1 for k in self.info if k[:2] in p) for f, p in self.TEMP.items()} | {
            "fans": sum(1 for k in self.info if k[0] == "F"), "power_keys": [k for k in self.info if k[0] == "P"]}

    def sample(self):
        v = {k: self.read(k, i) for k, i in self.info.items()}
        r = {}
        for field, prefixes in self.TEMP.items():
            ts = [x for k, x in v.items() if k[:2] in prefixes and x is not None and 10 < x < 150]  # unused keys read ~0
            if ts:
                r[field] = round(max(ts), 1)
        fans = [round(v[k]) for k in sorted(v) if k[0] == "F" and v[k] is not None]
        if fans:
            r["fan_rpm"] = fans
        for key, field in (("PSTR", "power_w"), ("PDTR", "dc_in_w")):
            if v.get(key) is not None and 0 <= v[key] < 2000:
                r[field] = round(v[key], 2)
        return r


class HIDTemps:
    """IOKit HID temperature sensors (IOHIDEventSystemClient: private API, no root). On M4/M5 they are only the PMU
    ("PMU tdie*", "PMU2 tdie*": power-management die points, well below the CPU/GPU hot spot under load), the SSD
    ("NAND CH0 temp") and the battery gauge; CPU/GPU temperatures come from the SMC instead."""
    GROUPS = {"pmu_temp_c": "tdie", "ssd_temp_c": "NAND"}

    def __init__(self):
        import ctypes
        import ctypes.util
        ct, vp = ctypes, ctypes.c_void_p
        cf = ct.CDLL(ct.util.find_library("CoreFoundation"))
        iok = ct.CDLL(ct.util.find_library("IOKit"))
        for fn, res, args in ((cf.CFStringCreateWithCString, vp, [vp, ct.c_char_p, ct.c_uint32]),
                              (cf.CFNumberCreate, vp, [vp, ct.c_int, vp]),
                              (cf.CFDictionaryCreate, vp, [vp, vp, vp, ct.c_long, vp, vp]),
                              (cf.CFArrayGetCount, ct.c_long, [vp]), (cf.CFArrayGetValueAtIndex, vp, [vp, ct.c_long]),
                              (cf.CFStringGetCString, ct.c_bool, [vp, ct.c_char_p, ct.c_long, ct.c_uint32]),
                              (cf.CFRelease, None, [vp]), (iok.IOHIDEventSystemClientCreate, vp, [vp]),
                              (iok.IOHIDEventSystemClientSetMatching, ct.c_int, [vp, vp]),
                              (iok.IOHIDEventSystemClientCopyServices, vp, [vp]),
                              (iok.IOHIDServiceClientCopyProperty, vp, [vp, vp]),
                              (iok.IOHIDServiceClientCopyEvent, vp, [vp, ct.c_int64, ct.c_int32, ct.c_int64]),
                              (iok.IOHIDEventGetFloatValue, ct.c_double, [vp, ct.c_int32])):
            fn.restype, fn.argtypes = res, args
        self.cf, self.iok = cf, iok
        utf8 = 0x08000100

        def cfstr(s):
            return cf.CFStringCreateWithCString(None, s.encode(), utf8)

        def cfnum(i):
            x = ct.c_int32(i)
            return cf.CFNumberCreate(None, 3, ct.byref(x))
        keys = (vp * 2)(cfstr("PrimaryUsagePage"), cfstr("PrimaryUsage"))
        vals = (vp * 2)(cfnum(0xff00), cfnum(5))  # Apple vendor page, temperature sensor
        match = cf.CFDictionaryCreate(None, keys, vals, 2, ct.addressof(vp.in_dll(cf, "kCFTypeDictionaryKeyCallBacks")),
                                      ct.addressof(vp.in_dll(cf, "kCFTypeDictionaryValueCallBacks")))
        self.client = iok.IOHIDEventSystemClientCreate(None)
        iok.IOHIDEventSystemClientSetMatching(self.client, match)
        services = iok.IOHIDEventSystemClientCopyServices(self.client)
        if not services:
            raise OSError("no HID temperature services")
        prod, buf = cfstr("Product"), ct.create_string_buffer(256)
        self.services = []
        for i in range(cf.CFArrayGetCount(services)):
            s = cf.CFArrayGetValueAtIndex(services, i)
            p = iok.IOHIDServiceClientCopyProperty(s, prod)
            if p:
                name = buf.value.decode(errors="replace") if cf.CFStringGetCString(p, buf, 256, utf8) else ""
                for field, sub in self.GROUPS.items():
                    if sub in name:
                        self.services.append((field, s))
                cf.CFRelease(p)
        self.keep = services  # the array owns the service refs
        if not self.services:
            raise OSError("no PMU or NAND temperature sensors")

    def describe(self):
        return {f: sum(1 for g, _ in self.services if g == f) for f in self.GROUPS}

    def sample(self):
        r = {}
        for field, s in self.services:
            ev = self.iok.IOHIDServiceClientCopyEvent(s, 15, 0, 0)  # kIOHIDEventTypeTemperature
            if ev:
                x = self.iok.IOHIDEventGetFloatValue(ev, 15 << 16)
                self.cf.CFRelease(ev)
                if 10 < x < 150 and x > r.get(field, -1):  # hottest of the group; drops unused (-9201) points
                    r[field] = round(x, 1)
        return r


class ThermalPressure:
    """System thermal pressure level from notify(3) key com.apple.system.thermalpressurelevel (no root)."""

    def __init__(self):
        import ctypes
        self.ct = ctypes
        self.libc = ctypes.CDLL(None)
        self.tok = ctypes.c_int()
        if self.libc.notify_register_check(b"com.apple.system.thermalpressurelevel", ctypes.byref(self.tok)):
            raise OSError("notify_register_check failed")

    def sample(self):
        st = self.ct.c_uint64()
        if self.libc.notify_get_state(self.tok, self.ct.byref(st)):
            return {}
        v = st.value
        return {"thermal_pressure": THERMAL_LEVELS[v] if v < len(THERMAL_LEVELS) else str(v)}


def power_name():
    """The name this machine's power reporter posts as (its short host name unless MACHINE_STATE_POWER_NAME)."""
    return os.environ.get("MACHINE_STATE_POWER_NAME") or sh("hostname -s").strip()


class Remote:
    """Ambient air temperature and this machine's wall watts from LAN JSON endpoints (MACHINE_STATE_AMBIENT_URL), fetched
    in a daemon thread every AMBIENT_EVERY_S so a slow or dead endpoint never delays a sample. Accepted shapes:
    {"air_c": C, "lines": [{"n": name, "w": W, "live": bool}]}, Awair {"temp": C}, fanctl {"air": {"t": C}}."""

    def __init__(self, sources, name):
        import threading
        self.sources, self.name, self.last = sources, name.lower().replace(" ", "-"), {}
        threading.Thread(target=self.loop, daemon=True).start()

    def fetch(self, url):
        import urllib.request
        with urllib.request.urlopen(url, timeout=3) as r:
            return json.load(r)

    def loop(self):
        while True:
            try:
                fresh = self.poll()
            except Exception:  # a bad reply never ends the thread
                fresh = False
            time.sleep(AMBIENT_EVERY_S if fresh else 10)  # retry sooner while the endpoints do not answer

    def poll(self):
        """One round over the sources; True if it got a new ambient reading."""
        got = {}
        for url, label in self.sources:
            if "ambient_c" in got and "wall_w" in got:
                break
            try:
                j = self.fetch(url)
            except Exception:
                continue
            if not isinstance(j, dict):
                continue
            t = j.get("air_c", j.get("temp"))
            if t is None and isinstance(j.get("air"), dict):
                t = j["air"].get("t")
            if "ambient_c" not in got and isinstance(t, (int, float)):
                got.update(ambient_c=round(float(t), 2), ambient_src=label, ambient_t=time.time())
            for l in j.get("lines") or j.get("rows") or []:
                if ("wall_w" not in got and isinstance(l, dict) and l.get("live", True) and
                        str(l.get("n", "")).lower().replace(" ", "-") == self.name and
                        isinstance(l.get("w"), (int, float))):
                    got.update(wall_w=round(float(l["w"]), 1), wall_t=time.time())
        fresh = "ambient_c" in got
        old = self.last
        for k, tk, extra in (("ambient_c", "ambient_t", "ambient_src"), ("wall_w", "wall_t", None)):
            # keep the previous reading up to 3 periods old (its age is recorded) when a round fails
            if k not in got and old.get(k) is not None and time.time() - old[tk] < 3 * AMBIENT_EVERY_S:
                got[k], got[tk] = old[k], old[tk]
                if extra:
                    got[extra] = old.get(extra)
        self.last = got
        return fresh

    def sample(self):
        g, now, r = self.last, time.time(), {}
        if g.get("ambient_c") is not None:
            r.update(ambient_c=g["ambient_c"], ambient_src=g["ambient_src"], ambient_age_s=round(now - g["ambient_t"]))
        if g.get("wall_w") is not None:
            r.update(wall_w=g["wall_w"], wall_w_age_s=round(now - g["wall_t"]))
        return r


class Probes:
    """Opens every thermal/power probe once; records what opened (and why not) for the host line."""

    def __init__(self):
        t0 = time.time()
        self.probes, self.info = [], {}
        for name, make in (("smc", SMC), ("hid", HIDTemps), ("thermal_pressure", ThermalPressure)):
            try:
                p = make()
                self.probes.append(p)
                self.info[name] = p.describe() if hasattr(p, "describe") else "ok"
            except Exception as e:  # not on this machine / this macOS: skip, say why
                self.info[name] = "unavailable: %s" % str(e)[:80]
        src = ambient_sources()
        if src:
            self.probes.append(Remote(src, power_name()))
            self.info["ambient_sources"] = [l for _, l in src]
            if os.environ.get("MACHINE_STATE_HOSTNAME") == "1" or os.environ.get("MACHINE_STATE_POWER_NAME"):
                self.info["wall_w_name"] = power_name()
        self.probes.append(Battery())
        self.info["probe_init_s"] = round(time.time() - t0, 3)

    def sample(self):
        r = {}
        for p in self.probes:
            try:
                r.update(p.sample())
            except Exception:
                pass
        return r


def sample(probes=None):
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
    if probes is not None:
        s.update(probes.sample())
    return s


def cpu_s():
    """CPU seconds (user + system) used by this process and its finished child commands."""
    return sum(r.ru_utime + r.ru_stime for r in (resource.getrusage(resource.RUSAGE_SELF),
                                                  resource.getrusage(resource.RUSAGE_CHILDREN)))


def do_sample(a):
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    probes = Probes()
    with open(a.out, "a") as f:
        f.write(json.dumps(dict(host_facts(a.label), probes=probes.info)) + "\n")
        while not stop:
            if a.until_pid:
                try:
                    os.kill(a.until_pid, 0)
                except OSError:
                    break
            c0 = cpu_s()
            s = sample(probes)
            s["sampler_cpu_ms"] = round(1000 * (cpu_s() - c0), 1)  # what this sample cost the machine
            f.write(json.dumps(s) + "\n")
            f.flush()
            for _ in range(int(a.interval * 10)):
                if stop:
                    break
                time.sleep(0.1)


STAT_FIELDS = ("cpu_temp_c", "gpu_temp_c", "pmu_temp_c", "ssd_temp_c", "fan_rpm_max", "power_w", "dc_in_w", "wall_w", "ambient_c",
               "battery_pct", "sampler_cpu_ms")


def energy(ss, key, max_gap_s=60):
    """Trapezoid integral of a watts field over the samples (J) and the seconds it covers; gaps > max_gap_s skipped."""
    j = covered = 0.0
    for a, b in zip(ss, ss[1:]):
        dt = b["t"] - a["t"]
        if isinstance(a.get(key), (int, float)) and isinstance(b.get(key), (int, float)) and 0 < dt <= max_gap_s:
            j += (a[key] + b[key]) / 2 * dt
            covered += dt
    return (round(j), round(covered)) if covered else (None, None)


def thermal_power_summary(ss):
    """New summary keys (older readers ignore them): min/mean/max per temperature/power field, worst thermal
    pressure, samples on battery, and energy over the run. energy_j integrates SMC system power (PSTR, the SoC and
    the rest of the board, before adapter loss); energy_wall_j integrates the wall watts from MACHINE_STATE_AMBIENT_URL
    (60 s averages). Tokens per joule = tokens generated / energy_j for a run the sampler spans (--until-pid)."""
    stats = {}
    for k in STAT_FIELDS:
        if k == "fan_rpm_max":
            v = [max(s["fan_rpm"]) for s in ss if s.get("fan_rpm")]
        else:
            v = [s[k] for s in ss if isinstance(s.get(k), (int, float)) and not isinstance(s.get(k), bool)]
        if v:
            stats[k] = {"min": min(v), "mean": round(sum(v) / len(v), 2), "max": max(v), "n": len(v)}
    tp = [s["thermal_pressure"] for s in ss if s.get("thermal_pressure") in THERMAL_LEVELS]
    batt = [s["on_battery"] for s in ss if isinstance(s.get("on_battery"), bool)]
    ej, ejs = energy(ss, "power_w")
    ew, ews = energy(ss, "wall_w")
    return {"thermal_power": stats or None,
            "thermal_pressure_max": max(tp, key=THERMAL_LEVELS.index) if tp else None,
            "thermal_pressure_not_nominal_samples": sum(1 for x in tp if x != "nominal") if tp else None,
            "on_battery_samples": sum(batt) if batt else None,
            "ambient_src": sorted({s["ambient_src"] for s in ss if s.get("ambient_src")}) or None,
            "energy_j": ej, "energy_j_covered_s": ejs, "energy_wall_j": ew, "energy_wall_j_covered_s": ews}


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
    out.update(thermal_power_summary(ss))
    print(json.dumps(out))


def background_qos():
    """Run the sampler (and the ioreg/pmset/ps it spawns) at macOS background priority: efficiency cores, throttled
    I/O, so it does not take CPU time from the benchmark it watches. Same as `taskpolicy -b`. Best effort."""
    try:
        if hasattr(os, "PRIO_DARWIN_PROCESS"):
            os.setpriority(os.PRIO_DARWIN_PROCESS, 0, os.PRIO_DARWIN_BG)
        else:
            import ctypes
            ctypes.CDLL(None).setpriority(4, 0, 0x1000)  # PRIO_DARWIN_PROCESS, self, PRIO_DARWIN_BG
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample"); p.add_argument("out"); p.add_argument("--interval", type=float, default=5)
    p.add_argument("--until-pid", type=int); p.add_argument("--label", default="")
    p = sub.add_parser("summary"); p.add_argument("out"); p.add_argument("--ignore")
    p.add_argument("--full-cmd", action="store_true", help="name processes by full command line (may hold paths)")
    a = ap.parse_args()
    if a.cmd == "sample":
        background_qos()
        do_sample(a)
    else:
        do_summary(a)


if __name__ == "__main__":
    sys.exit(main())
