#!/usr/bin/env python3
"""Rewrite home directories in result rows as ~: glimmer_scrub_home.py ROWS.jsonl [--redact WORD ...] [--machine A=B ...]

Rows can carry a machine's home path (/Users/<name>) inside command lines and file names, sometimes cut off mid-name
where a probe truncates a command. This replaces every /Users/<name> (up to the next / or the end of the string) with
~ in every string, in place, and prints what it changed (row number, count) to stderr. Numbers and keys are untouched.
--redact WORD (repeatable): every string holding WORD (case ignored), such as a process command line that names a
private host or app, becomes "<redacted>" and is counted the same way. --machine A=B (repeatable): a "machine" value
equal to A (a host name) becomes B (the repo's machine labels: m4max, m5max), counted the same way.
Always, also counted: in a "rowguard" record, the command lines of other processes (a "cmd" field; the commands in
foreign_cpu, foreign_disk and foreign_gpu_clients_new*) become "<redacted>", and its own processes' command lines
(own_procs, own_helpers) keep each word's last path component (run dirs and model dirs dropped); a "dflash" value
that is a path becomes its last component.
"""
import json
import os
import re
import sys

HOME = re.compile(r"/Users/[^/]*")
REDACT = []
MACHINE = {}


def scrub(v, n):
    if isinstance(v, str):
        if any(w in v.lower() for w in REDACT):
            n[0] += 1
            return "<redacted>"
        r, k = HOME.subn("~", v)
        n[0] += k
        return r
    if isinstance(v, list):
        return [scrub(x, n) for x in v]
    if isinstance(v, dict):
        out = {}
        for k, x in v.items():
            if k == "machine" and isinstance(x, str) and x in MACHINE:
                n[0] += 1
                out[k] = MACHINE[x]
            elif k == "rowguard" and isinstance(x, dict):
                out[k] = scrub(guard(x, n), n)
            elif k == "dflash" and isinstance(x, str) and "/" in x:
                n[0] += 1
                out[k] = os.path.basename(x.rstrip("/"))
            else:
                out[k] = scrub(x, n)
        return out
    return v


def words(cmd, n):
    """a command line with each word cut to its last path component"""
    r = " ".join(os.path.basename(w.rstrip("/")) if "/" in w else w for w in cmd.split(" "))
    n[0] += r != cmd
    return r


def redact_cmds(v, n):
    """every command line in v (a "cmd" field, or the first string of a pid's list) as "<redacted>" """
    if isinstance(v, dict):
        out = {}
        for k, x in v.items():
            if k == "cmd" and isinstance(x, str):
                n[0] += 1
                out[k] = "<redacted>"
            else:
                out[k] = redact_cmds(x, n)
        return out
    if isinstance(v, list) and v and isinstance(v[0], str):
        n[0] += 1
        return ["<redacted>"] + v[1:]
    if isinstance(v, str):
        n[0] += 1
        return "<redacted>"
    return v


def guard(g, n):
    """a rowguard record with other processes' command lines redacted and its own cut to file names"""
    g = dict(g)
    for k, x in g.items():
        if k == "own_procs" and isinstance(x, list):
            g[k] = [[words(e, n) if isinstance(e, str) else e for e in p] if isinstance(p, list) else p for p in x]
        elif k == "own_helpers" and isinstance(x, dict):
            g[k] = {pid: [words(e, n) if isinstance(e, str) else e for e in p] if isinstance(p, list) else p
                    for pid, p in x.items()}
        elif k.endswith("_evidence") or k in ("foreign_cpu", "foreign_disk") or k.startswith("foreign_gpu_clients_new"):
            g[k] = {pid: redact_cmds(p, n) for pid, p in x.items()} if isinstance(x, dict) else redact_cmds(x, n)
    return g


def main():
    path = sys.argv[1]
    a = sys.argv[2:]
    if len(a) % 2 or any(x not in ("--redact", "--machine") for x in a[::2]):
        sys.exit("usage: glimmer_scrub_home.py ROWS.jsonl [--redact WORD ...] [--machine A=B ...]")
    for flag, v in zip(a[::2], a[1::2]):
        if flag == "--redact":
            REDACT.append(v.lower())
        elif "=" in v:
            MACHINE[v.split("=", 1)[0]] = v.split("=", 1)[1]
        else:
            sys.exit("--machine takes A=B")
    out = []
    for i, line in enumerate(open(path)):
        if not line.strip():
            continue
        n = [0]
        out.append(json.dumps(scrub(json.loads(line), n)))
        if n[0]:
            print(f"row {i + 1}: {n[0]} replaced", file=sys.stderr)
    tmp = path + ".tmp"  # written whole, then renamed over the rows: an interrupted run leaves them as they were
    with open(tmp, "w") as f:
        f.write("\n".join(out) + "\n")
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
