#!/usr/bin/env python3
"""The CI checks that need no GPU and no build (stdlib only, Python 3.9+). Limits come from tools/ci/limits.json.

  python3 tools/ci/check.py                     # every check below
  python3 tools/ci/check.py docs paths          # some of them
  python3 tools/ci/check.py version --eryth-bin build/eryth   # also compare a built binary's --version

Checks:
  docs     README.md and every other Markdown doc within its byte budget
  paths    every relative link, and every tools/, docs/, src/, server/, server-rs/ or python/ path, named in the
           Markdown docs exists (or is gitignored, a local file by design)
  version  one version in pyproject.toml, server-rs/Cargo.toml and Cargo.lock; `eryth --version` prints the crate
           version (server-rs/src/lib.rs: env!("CARGO_PKG_VERSION")), checked in source, and with --eryth-bin also by
           running the binary
  lines    source files at most source_max_lines lines; files in the baseline may not grow past their entry
  canon    tools/canon_publish.py regenerates README.md and docs/ with no change (the files are restored afterwards)
  tests    the measurement tools' unit tests: tools/test_rowguard.py, tools/bench/clibench_parse.py --selftest
Exit status 1 if any check fails.
"""
import argparse
import fnmatch
import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIMITS = os.path.join(ROOT, "tools/ci/limits.json")
GH = os.environ.get("GITHUB_ACTIONS") == "true"


def rel(p):
    return os.path.relpath(p, ROOT)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def tracked():
    return [f for f in git("ls-files", "-z").split("\0") if f]


def warn(msg):
    print(f"::warning::{msg}" if GH else f"warning: {msg}")


def docs_list(lim):
    out = set()
    for g in lim["doc_globs"]:
        out.update(rel(p) for p in glob.glob(os.path.join(ROOT, g), recursive=True))
    files = set(tracked())
    return sorted(p for p in out if p in files)


# ------------------------------------------------------------------------------------------------------------ docs
def check_docs(lim, a):
    budgets, errs = lim["doc_max_bytes"], []
    for d in docs_list(lim):
        n = os.path.getsize(os.path.join(ROOT, d))
        cap = budgets.get(d, budgets["*"])
        if n > cap:
            errs.append(f"{d}: {n} bytes, budget {cap}: cut it (AGENTS.md: docs describe the project as it is now)")
    return errs


# ----------------------------------------------------------------------------------------------------------- paths
LINK = re.compile(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
NAMED = re.compile(r"(?<![\w./-])((?:\.\./)*(?:tools|docs|server|server-rs|src|python)/[\w./-]*[\w/])")
FENCE = re.compile(r"^(```|~~~)")


def ignored(path):
    return subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT).returncode == 0


def check_paths(lim, a):
    errs = []
    for d in docs_list(lim):
        here = os.path.dirname(os.path.join(ROOT, d))
        for i, line in enumerate(open(os.path.join(ROOT, d), encoding="utf-8"), 1):
            refs = []
            for m in LINK.finditer(line):
                t = m.group(1).split("#", 1)[0]
                if t and not re.match(r"^[a-z][a-z0-9+.-]*:", t) and not t.startswith("/"):
                    refs.append((t, os.path.normpath(os.path.join(here, t))))
            for m in NAMED.finditer(LINK.sub("", line)):
                t = m.group(1)
                if any(c in line[max(0, m.start() - 1):m.end() + 1] for c in "<>$*{}"):
                    continue  # a pattern (docs/perf-<chip>.svg), not a path
                base = here if t.startswith("../") else ROOT
                refs.append((t, os.path.normpath(os.path.join(base, t))))
            for t, p in refs:
                if any(c in t for c in "<>$*{}"):
                    continue
                if not os.path.exists(p) and not ignored(rel(p)):
                    errs.append(f"{d}:{i}: names {t}, which does not exist")
    return errs


# --------------------------------------------------------------------------------------------------------- version
def toml_version(path, section):
    """version = "..." in [section] of a TOML file (no tomllib on Python 3.9)."""
    cur = None
    for line in open(os.path.join(ROOT, path), encoding="utf-8"):
        s = line.strip()
        if s.startswith("["):
            cur = s.strip("[]").strip()
        elif cur == section:
            m = re.match(r'version\s*=\s*"([^"]+)"', s)
            if m:
                return m.group(1)
    return None


def lock_version(name):
    txt = open(os.path.join(ROOT, "server-rs/Cargo.lock"), encoding="utf-8").read()
    m = re.search(r'\[\[package\]\]\nname = "' + re.escape(name) + r'"\nversion = "([^"]+)"', txt)
    return m.group(1) if m else None


def check_version(lim, a):
    errs = []
    vs = {
        "pyproject.toml [project]": toml_version("pyproject.toml", "project"),
        "server-rs/Cargo.toml [package]": toml_version("server-rs/Cargo.toml", "package"),
        "server-rs/Cargo.lock eryth-server": lock_version("eryth-server"),
    }
    for k, v in vs.items():
        if not v:
            errs.append(f"{k}: no version found")
    if len(set(vs.values())) != 1:
        errs.append("versions differ: " + ", ".join(f"{k} {v}" for k, v in vs.items()))
    want = vs["pyproject.toml [project]"]
    # what `eryth --version` prints: the engine's main() hands --version to the server crate, which prints its own
    # package version
    lib = open(os.path.join(ROOT, "server-rs/src/lib.rs"), encoding="utf-8").read()
    if 'pub const VERSION: &str = env!("CARGO_PKG_VERSION");' not in lib or 'println!("eryth {VERSION}")' not in lib:
        errs.append("server-rs/src/lib.rs: `eryth --version` no longer prints env!(\"CARGO_PKG_VERSION\"); "
                    "update this check to read the version from where it now comes from")
    if a.eryth_bin:
        out = subprocess.run([a.eryth_bin, "--version"], capture_output=True, text=True).stdout.strip()
        if out != f"eryth {want}":
            errs.append(f"{a.eryth_bin} --version printed {out!r}, expected 'eryth {want}'")
    return errs


# ----------------------------------------------------------------------------------------------------------- lines
def check_lines(lim, a):
    cap, errs = lim["source_max_lines"], []
    base = json.load(open(os.path.join(ROOT, lim["source_baseline"]), encoding="utf-8"))
    base = {k: v for k, v in base.items() if not k.startswith("_")}
    files = tracked()
    for f in files:
        if os.path.splitext(f)[1] not in lim["source_suffixes"] or not os.path.isfile(os.path.join(ROOT, f)):
            continue
        with open(os.path.join(ROOT, f), "rb") as fh:
            n = sum(1 for _ in fh)
        if f in base:
            if n > base[f]:
                errs.append(f"{f}: {n} lines, more than its baseline {base[f]}: split it by subsystem instead")
            elif n < base[f]:
                warn(f"{f}: {n} lines, under its baseline {base[f]}: lower the entry in {lim['source_baseline']}"
                     f" to {n}" + (" (or remove it: the file is now under the ceiling)" if n <= cap else ""))
        elif n > cap:
            errs.append(f"{f}: {n} lines, over the {cap}-line ceiling: split it by subsystem")
    for f in base:
        if f not in files:
            errs.append(f"{lim['source_baseline']}: {f} is not in the repository; remove its entry")
    return errs


# ----------------------------------------------------------------------------------------------------------- canon
def snapshot():
    snap = {}
    for top in ("README.md", "docs"):
        p = os.path.join(ROOT, top)
        paths = [p] if os.path.isfile(p) else [os.path.join(d, f) for d, _, fs in os.walk(p) for f in fs]
        for q in paths:
            with open(q, "rb") as fh:
                snap[q] = fh.read()
    return snap


def check_canon(lim, a):
    before = snapshot()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools/canon_publish.py")], cwd=ROOT,
                       capture_output=True, text=True)
    after = snapshot()
    changed = sorted(rel(p) for p in set(before) | set(after) if before.get(p) != after.get(p))
    for p, data in before.items():  # put the tree back as it was
        if after.get(p) != data:
            with open(p, "wb") as fh:
                fh.write(data)
    for p in set(after) - set(before):
        os.remove(p)
    if r.returncode:
        return [f"tools/canon_publish.py failed ({r.returncode}):\n{r.stdout}{r.stderr}"]
    return [f"{p}: differs from what tools/canon_publish.py generates; run it and commit the result"
            for p in changed]


# ----------------------------------------------------------------------------------------------------------- tests
TESTS = [["tools/test_rowguard.py"], ["tools/bench/clibench_parse.py", "--selftest"]]


def check_tests(lim, a):
    errs = []
    for t in TESTS:
        r = subprocess.run([sys.executable, os.path.join(ROOT, t[0]), *t[1:]], cwd=ROOT, capture_output=True,
                           text=True)
        if r.returncode:
            errs.append(f"{' '.join(t)} failed ({r.returncode}):\n{r.stdout}{r.stderr}")
    return errs


CHECKS = {"docs": check_docs, "paths": check_paths, "version": check_version, "lines": check_lines,
          "canon": check_canon, "tests": check_tests}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checks", nargs="*", choices=[[]] + list(CHECKS), metavar="CHECK",
                    help="checks to run: " + ", ".join(CHECKS) + " (default: all)")
    ap.add_argument("--eryth-bin", help="a built eryth binary whose --version the version check also compares")
    a = ap.parse_args()
    lim = json.load(open(LIMITS, encoding="utf-8"))
    failed = 0
    for name in a.checks or CHECKS:
        errs = CHECKS[name](lim, a)
        print(f"{'FAIL' if errs else 'ok  '} {name}")
        for e in errs:
            print(f"::error::{e}" if GH else f"  {e}")
        failed += bool(errs)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
