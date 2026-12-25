#!/usr/bin/env python3
"""Read a GPU job queue's contention record for one benchmark row (rowguard.py; the queue is tools/gpu_queue.py's).

The job queue contract: a queue command run as `QUEUE --bench --name NAME -- CMD` holds the machine's GPU lock, waits
for a quiet machine and runs CMD with three variables that share one prefix P: P_JOB_ID, P_JOB_MODE (bench) and
P_JOB_RECORD (absolute path of the record, a JSON object whose "format" is "<queue>-job-record/1"). The queue samples
the machine every sample_ms while the job runs and rewrites the record atomically after each sample;
`samples_path`, when present, is a JSONL file it appends every sample to (the record itself may be rewritten less
often for long jobs). A sample is {t_ms: wall-clock ms at the END of its interval, dt_ms, foreign_cpu_pct (% of one
core over the interval, all foreign processes), foreign_gpu_ms (GPU time foreign processes gained), foreign_disk_mbs,
own_cpu_pct, thermal, top: [[pid, cpu %, gpu ms]] (up to 5)}. Foreign means outside the job's process tree; the job's
ancestors (its shell, the agent) are recorded but not counted. The record also names the services the queue found
(services[]: name, action paused/deprioritized/kept), what it held back (held), how it reached quiet (quiet), its
memory-bandwidth note (mem_bw) and its thresholds.

for_row(path, start_ms, end_ms) waits (up to WAIT_S, 3 s) until the record has a sample that ends at or after the row
end, then judges the row window [start_ms, end_ms] from the samples whose interval overlaps it (a sample that
straddles an edge counts whole, so the window verdict can only be stricter than an exact slice):
- foreign CPU: a foreign process in `top` averages more than thresholds.cpu_avg_pct % of one core over the window, or
  exceeds thresholds.cpu_s_short s in a row shorter than 60 s (falling back to aggregate foreign_cpu_pct when no sample
  carries `top`);
- foreign GPU: more than thresholds.gpu_ms ms over the window;
- foreign disk: more than thresholds.disk_mb MB over the window;
- a sample that lists a failed probe (probe_failures, when the queue adds it per sample).
Thresholds missing from the record fall back to rowguard's own limits (5 %, 3 s, 50 ms, 200 MB). The window is
covered when the overlapping samples run from at or before the row start to at or after its end with no gap longer
than GAP_MS (250 ms) between them. An uncovered window is recorded as such and is not contended by itself (the
samples it does have are still judged); a record that cannot be read, has another format or holds a field of the
wrong type is recorded as an error and never makes the row contended: rowguard's own sampling is the verdict then.
Unknown fields are ignored (the format only ever adds fields).
"""
import hashlib
import json
import os
import re
import time

FORMAT = re.compile(r"[a-z0-9][a-z0-9-]*-job-record/1")
WAIT_S = 3.0
POLL_S = 0.2
GAP_MS = 250
DEFAULTS = {"cpu_avg_pct": 5.0, "cpu_s_short": 3.0, "gpu_ms": 50.0, "disk_mb": 200.0}
SAMPLE_NUM = ("t_ms", "dt_ms", "foreign_cpu_pct", "foreign_gpu_ms", "foreign_disk_mbs")


class Malformed(ValueError):
    pass


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def check_sample(s):
    """A sample as the contract writes it, or Malformed (a wrong type is rejected, never defaulted)."""
    if not isinstance(s, dict):
        raise Malformed("a sample is not an object")
    for k in SAMPLE_NUM:
        if not _num(s.get(k)):
            raise Malformed("sample field %s is %r, not a number" % (k, s.get(k)))
    if s["dt_ms"] < 0:
        raise Malformed("sample dt_ms < 0")
    top = s.get("top", [])
    if not isinstance(top, list) or not all(isinstance(x, list) and len(x) >= 3 and all(_num(v) for v in x[:3])
                                            for x in top):
        raise Malformed("sample top is not [[pid, cpu %, gpu ms], ...]")
    return s


def load(path):
    """(record, raw bytes) of a record file. Malformed when it is not JSON, has another format or a field the window
    needs has the wrong type; OSError when it cannot be read."""
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        rec = json.loads(raw)
    except ValueError as e:
        raise Malformed("not JSON: %s" % e)
    if not isinstance(rec, dict):
        raise Malformed("not a JSON object")
    if not isinstance(rec.get("format"), str) or not FORMAT.fullmatch(rec["format"]):
        raise Malformed("format %r, not <queue>-job-record/1" % (rec.get("format"),))
    if not isinstance(rec.get("samples", []), list):
        raise Malformed("samples is not a list")
    for k in ("services",):
        if not isinstance(rec.get(k, []), list) or not all(isinstance(x, dict) for x in rec.get(k, [])):
            raise Malformed("%s is not a list of objects" % k)
    for k in ("thresholds", "foreign", "mem_bw", "quiet", "held"):
        if not isinstance(rec.get(k, {}), dict):
            raise Malformed("%s is not an object" % k)
    for k, v in (rec.get("thresholds") or {}).items():
        if k in DEFAULTS and not _num(v):
            raise Malformed("thresholds.%s is %r, not a number" % (k, v))
    if rec.get("samples_path") is not None and not isinstance(rec["samples_path"], str):
        raise Malformed("samples_path is not a string")
    return rec, raw


def samples_of(rec):
    """(samples, source): from samples_path (JSONL; a last line without its newline is being written and is left
    out) when the file exists, else the record's samples[]. Every sample is checked (Malformed on a wrong type)."""
    sp = rec.get("samples_path")
    if sp:
        try:
            with open(sp, "rb") as fh:
                text = fh.read().decode("utf-8", "replace")
        except OSError:
            text = None
        if text is not None:
            lines = text.split("\n")[:-1]   # the part after the last newline is incomplete (or empty)
            out = []
            for ln in lines:
                if ln.strip():
                    try:
                        out.append(json.loads(ln))
                    except ValueError:
                        raise Malformed("samples_path line is not JSON")
            return [check_sample(s) for s in out], "samples_path"
    return [check_sample(s) for s in rec.get("samples", [])], "record"


def window(rec, samples, start_ms, end_ms):
    """The record's view of [start_ms, end_ms]: foreign CPU/GPU/disk, coverage, verdict and reasons."""
    th = dict(DEFAULTS)
    th.update({k: float(v) for k, v in (rec.get("thresholds") or {}).items() if k in DEFAULTS})
    ss = sorted((s for s in samples if s["t_ms"] > start_ms and s["t_ms"] - s["dt_ms"] < end_ms),
                key=lambda s: s["t_ms"])
    covered = bool(ss) and ss[0]["t_ms"] - ss[0]["dt_ms"] <= start_ms + GAP_MS and ss[-1]["t_ms"] >= end_ms
    gaps = []
    for a, b in zip(ss, ss[1:]):
        if b["t_ms"] - b["dt_ms"] > a["t_ms"] + GAP_MS:
            gaps.append([a["t_ms"], b["t_ms"] - b["dt_ms"]])
    covered = covered and not gaps
    span_s = sum(s["dt_ms"] for s in ss) / 1000.0
    row_s = max(0.0, (end_ms - start_ms) / 1000.0)
    cpu_s = sum(s["foreign_cpu_pct"] / 100.0 * s["dt_ms"] / 1000.0 for s in ss)
    gpu_ms = sum(s["foreign_gpu_ms"] for s in ss)
    disk_mb = sum(s["foreign_disk_mbs"] * s["dt_ms"] / 1000.0 for s in ss)
    avg = 100.0 * cpu_s / span_s if span_s > 0 else 0.0
    top = {}
    for s in ss:
        for x in s.get("top", []):
            e = top.setdefault(int(x[0]), [0.0, 0.0])
            e[0] += x[1] / 100.0 * s["dt_ms"] / 1000.0
            e[1] += x[2]
    names = {p.get("pid"): p.get("cmd") for p in (rec.get("foreign") or {}).get("processes", []) or []
             if isinstance(p, dict)}
    reasons = []
    if top:
        for pid, (c_s, _) in sorted(top.items(), key=lambda kv: -kv[1][0]):
            p_avg = 100.0 * c_s / span_s if span_s > 0 else 0.0
            who = (" %s" % names[pid].split()[0]) if names.get(pid) else ""
            if p_avg > th["cpu_avg_pct"]:
                reasons.append("pid %d%s foreign CPU %.1f %% of one core on average > %g"
                               % (pid, who, p_avg, th["cpu_avg_pct"]))
            if row_s < 60 and c_s > th["cpu_s_short"]:
                reasons.append("pid %d%s foreign CPU %.2f s in a row under 60 s > %g"
                               % (pid, who, c_s, th["cpu_s_short"]))
    else:
        if avg > th["cpu_avg_pct"]:
            reasons.append("foreign CPU %.1f %% of one core on average > %g" % (avg, th["cpu_avg_pct"]))
        if row_s < 60 and cpu_s > th["cpu_s_short"]:
            reasons.append("foreign CPU %.2f s in a row under 60 s > %g" % (cpu_s, th["cpu_s_short"]))
    if gpu_ms > th["gpu_ms"]:
        reasons.append("foreign GPU %.1f ms > %g" % (gpu_ms, th["gpu_ms"]))
    if disk_mb > th["disk_mb"]:
        reasons.append("foreign disk %.1f MB > %g" % (disk_mb, th["disk_mb"]))
    failed = [s["t_ms"] for s in ss if s.get("probe_failures")]
    if failed:
        reasons.append("probe failed in %d samples" % len(failed))
    top_l = sorted(([pid, names.get(pid), round(c, 2), round(g, 1)] for pid, (c, g) in top.items()),
                   key=lambda x: (-x[2], -x[3]))[:5]
    thermal = sorted({s.get("thermal") for s in ss if isinstance(s.get("thermal"), str)})
    return {"samples": len(ss), "span_s": round(span_s, 3), "row_s": round(row_s, 3), "covered": covered,
            "gaps_ms": gaps, "foreign_cpu_s": round(cpu_s, 3), "foreign_cpu_avg_pct": round(avg, 2),
            "foreign_gpu_ms": round(gpu_ms, 1), "foreign_disk_mb": round(disk_mb, 1), "thermal": thermal,
            "top_cpu_s_gpu_ms": top_l, "thresholds": th,
            "contended": bool(reasons), "contended_reasons": reasons}


def summary(rec):
    """The record's own fields a row keeps (no samples, no command lines)."""
    sv = [{k: x.get(k) for k in ("name", "policy", "action", "gpu_gb", "mem_gb")} for x in rec.get("services") or []]
    f = rec.get("foreign") or {}
    return {"job_id": rec.get("id"), "name": rec.get("name"), "machine": rec.get("machine"),
            "queue_mode": rec.get("queue_mode"), "classes": rec.get("classes"), "state": rec.get("state"),
            "sample_ms": rec.get("sample_ms"), "quiet": rec.get("quiet"), "held": rec.get("held"),
            "services": sv, "services_paused": [x["name"] for x in sv if x.get("action") == "paused"],
            "job_foreign": {k: f.get(k) for k in ("cpu_s", "cpu_avg_pct_of_core", "gpu_ms", "disk_mb", "pageins")},
            "job_contended": rec.get("contended"), "job_contended_reasons": rec.get("contended_reasons"),
            "mem_bw": rec.get("mem_bw"), "probe_failures": rec.get("probe_failures")}


def for_row(path, start_ms, end_ms, copy_to=None, wait_s=WAIT_S, clock=time):
    """The `job_record` block of a row's INFO_JSON. Waits up to wait_s for a sample ending at or after end_ms (or the
    record's state "done"). copy_to: a path prefix; the record as read goes to <copy_to>.json and the window's
    samples to <copy_to>.samples.jsonl. Never raises: a problem is recorded in `error`, and such a block is not
    contended."""
    out = {"record": path, "row_start_ms": int(start_ms), "row_end_ms": int(end_ms), "contended": False}
    t0 = clock.time()
    rec = raw = ss = src = None
    err = None
    while True:
        try:
            rec, raw = load(path)
            ss, src = samples_of(rec)
            err = None
            if any(s["t_ms"] >= end_ms for s in ss) or rec.get("state") == "done":
                break
        except Malformed as e:   # a file being replaced can read as cut short: retry until the wait ends
            err = "malformed record: %s" % e
        except OSError as e:
            err = "record not readable: %s" % e
        if clock.time() - t0 >= wait_s:
            break
        clock.sleep(POLL_S)
    out["waited_s"] = round(clock.time() - t0, 2)
    if err:
        out["error"] = err
        out["covered"] = False
        return out
    out["sha256"] = hashlib.sha256(raw).hexdigest()
    out["samples_source"] = src
    try:
        out.update(summary(rec))
        w = window(rec, ss, start_ms, end_ms)
    except Exception as e:   # a shape the contract does not allow: recorded, never a crash of the row's guard
        out.update(error="malformed record: %s: %s" % (type(e).__name__, e), covered=False, contended=False)
        return out
    out["window"] = w
    out["covered"] = w["covered"]
    out["contended"] = w["contended"]
    if not w["covered"]:
        out["error"] = "record does not cover the row window (last sample t_ms %s, row end %d)" % (
            max((s["t_ms"] for s in ss), default=None), end_ms)
    if copy_to:
        try:
            with open(copy_to + ".json", "wb") as fh:
                fh.write(raw)
            with open(copy_to + ".samples.jsonl", "w") as fh:
                for s in ss:
                    if s["t_ms"] > start_ms and s["t_ms"] - s["dt_ms"] < end_ms:
                        fh.write(json.dumps(s) + "\n")
            out["copy"] = [copy_to + ".json", copy_to + ".samples.jsonl"]
        except OSError as e:
            out["copy_error"] = str(e)
    return out


def job_env(env=None):
    """{prefix, job_id, record, mode} of the queue job this process runs in (P_JOB_ID and P_JOB_RECORD both set, see
    the module docstring), or None. Several such prefixes: the one whose record file exists, else the first by name."""
    env = os.environ if env is None else env
    found = sorted(k[:-len("_JOB_RECORD")] for k in env
                   if k.endswith("_JOB_RECORD") and len(k) > len("_JOB_RECORD") and env.get(k)
                   and env.get(k[:-len("_JOB_RECORD")] + "_JOB_ID"))
    if not found:
        return None
    p = next((x for x in found if os.path.isfile(env[x + "_JOB_RECORD"])), found[0])
    return {"prefix": p, "job_id": env[p + "_JOB_ID"], "record": env[p + "_JOB_RECORD"], "mode": env.get(p + "_JOB_MODE")}
