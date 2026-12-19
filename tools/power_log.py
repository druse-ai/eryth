#!/usr/bin/env python3
"""Log the Mac's system power while a benchmark runs, for tokens per joule.

  power_log.py OUT.jsonl --until-pid PID [--interval 0.25]
  power_log.py energy POWER.jsonl T0 T1          prints {"energy_j", "mean_w", "samples"} over [T0, T1] (Unix s)

Every --interval s one line {"t": Unix seconds, "power_w": W}: SMC system total power (PSTR, the SoC and the rest of
the board, before adapter loss; tools/machine_state.py's probe, no sudo). PSTR is itself an average the SMC updates
about once a second, so a window shorter than a few seconds is only roughly resolved; `energy` reports how many
updates fell in the window. Stops when PID exits. Fails closed: if the probe gives no reading at the start, the
first line is {"error": ...} and the exit status 1; a sample with no reading is written with "power_w": null.

energy: the mean of the readings inside the window times its length (the readings are averages already). With no
reading inside the window it prints null values and exits 1: a missing reading is never a zero.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def log(out, pid, interval):
    import machine_state as ms
    smc = ms.SMC()
    with open(out, "w", buffering=1) as f:
        first = smc.sample().get("power_w")
        if not isinstance(first, (int, float)):
            f.write(json.dumps({"error": "no SMC system power reading (PSTR)"}) + "\n")
            return 1
        while alive(pid):
            w = smc.sample().get("power_w")
            f.write(json.dumps({"t": round(time.time(), 3), "power_w": w if isinstance(w, (int, float)) else None}) + "\n")
            time.sleep(interval)
    return 0


def energy(path, t0, t1):
    return energy_rows([json.loads(l) for l in open(path) if l.strip()], t0, t1)


def energy_rows(rows, t0, t1):
    if any("error" in r for r in rows):
        return {"energy_j": None, "mean_w": None, "samples": 0, "error": "power log failed"}
    # each reading is the SMC's average over about the second before it: take readings from t0 to t1 + 1 s
    w = [r["power_w"] for r in rows if t0 <= r["t"] <= t1 + 1.0 and r.get("power_w") is not None]
    updates = len({x for x in w})
    if not w or t1 <= t0:
        return {"energy_j": None, "mean_w": None, "samples": 0}
    m = sum(w) / len(w)
    return {"energy_j": round(m * (t1 - t0), 2), "mean_w": round(m, 2), "samples": len(w), "updates": updates}


def main():
    a = sys.argv[1:]
    if a and a[0] == "energy" and len(a) == 4:
        e = energy(a[1], float(a[2]), float(a[3]))
        print(json.dumps(e))
        sys.exit(0 if e["energy_j"] is not None else 1)
    if len(a) >= 3 and a[1] == "--until-pid":
        interval = float(a[a.index("--interval") + 1]) if "--interval" in a else 0.25
        sys.exit(log(a[0], int(a[2]), interval))
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
