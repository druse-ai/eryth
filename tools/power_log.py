#!/usr/bin/env python3
"""Log the Mac's system power while a benchmark runs, for tokens per joule.

  power_log.py OUT.jsonl --until-pid PID [--interval 0.25]
  power_log.py energy POWER.jsonl T0 T1          prints {"energy_j", "mean_w", "samples"} over [T0, T1] (Unix s)

Every --interval s one line {"t": Unix seconds, "power_w": W}: SMC system total power (PSTR, the SoC and the rest of
the board, before adapter loss; tools/machine_state.py's probe, no sudo). PSTR is itself an average the SMC updates
about once a second, so a window shorter than a few seconds is only roughly resolved; `energy` reports how many
updates came in the window or the second after it. Stops when PID exits. Fails closed: if the probe gives no reading
at the start, the first line is {"error": ...} and the exit status 1; a sample with no reading is written with
"power_w": null.

energy: the power each SMC update reports for the second before it, integrated over the window (power_at). When the
log failed, a sample near the window has no reading, or the log does not cover the window, it prints null values and
exits 1: a missing reading is never a zero.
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


def changes(rows):
    """The SMC updates the log shows: (u, W) for each change of value, u halfway between the two samples."""
    return [((rows[i - 1]["t"] + rows[i]["t"]) / 2, rows[i]["power_w"]) for i in range(1, len(rows))
            if rows[i]["power_w"] != rows[i - 1]["power_w"]]


def power_at(rows, x, ch=None):
    """Power in W at time x, or None where the log cannot tell. A reading is the SMC's average over the second before
    its latest update (it updates about once a second), so a change at u to W covers (u - 1, u]; before that, the
    value before the change held (updates with an unchanged value do not show). Power at x comes from the first change
    after x; after the last change the last value holds while the log runs at least 1.5 s past x (an update with that
    value must have come after x); the first value holds back to 1 s before the log starts."""
    ch = changes(rows) if ch is None else ch
    for k, (u, v) in enumerate(ch):
        if u >= x:
            if x > u - 1.0:
                return v
            if k > 0:
                return ch[k - 1][1]
            return rows[0]["power_w"] if x >= rows[0]["t"] - 1.0 else None
    return rows[-1]["power_w"] if rows and rows[-1]["t"] >= x + 1.5 else None


def energy_rows(rows, t0, t1):
    """Energy over [t0, t1]: power_at integrated in 0.01 s steps. Null, never zero, when the log failed, a sample near
    the window has no reading, or the log does not cover the window."""
    if any("error" in r for r in rows):
        return {"energy_j": None, "mean_w": None, "samples": 0, "error": "power log failed"}
    rows = sorted((r for r in rows if t0 - 4.0 <= r["t"] <= t1 + 4.0), key=lambda r: r["t"])
    n = sum(t0 <= r["t"] <= t1 for r in rows)
    if t1 <= t0 or not rows:
        return {"energy_j": None, "mean_w": None, "samples": n}
    if any(r.get("power_w") is None for r in rows):
        return {"energy_j": None, "mean_w": None, "samples": n, "error": "probe failed (a sample near the window has no reading)"}
    steps = max(1, round((t1 - t0) / 0.01))
    dt, e, ch = (t1 - t0) / steps, 0.0, changes(rows)
    for i in range(steps):
        v = power_at(rows, t0 + (i + 0.5) * dt, ch)
        if v is None:
            return {"energy_j": None, "mean_w": None, "samples": n, "error": "the log does not cover the window"}
        e += v * dt
    upd = sum(t0 < u <= t1 + 1.0 for u, _ in ch)
    return {"energy_j": round(e, 2), "mean_w": round(e / (t1 - t0), 2), "samples": n, "updates": upd}


def row_energy(rows, r):
    """A bench row's "energy": its decode window's energy and tokens per joule, null with an error when the row has no
    decode window (decode_t0, decode_t1) or the log cannot give it."""
    if "decode_t0" not in r or "decode_t1" not in r:
        return {"energy_j": None, "tokens_per_j": None, "error": "the row has no decode window"}
    e = energy_rows(rows, r["decode_t0"], r["decode_t1"])
    n = r["decode_tps"] * r["decode_s"]
    return {**e, "decode_tokens": round(n), "tokens_per_j": round(n / e["energy_j"], 4) if e["energy_j"] else None,
            "probe": "SMC system power (PSTR), tools/power_log.py"}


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
