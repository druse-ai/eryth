"""`eryth report` and the server's GET /report against mock_engine.py: no GPU, no weights.

Checks the JSON against docs/report-schema.json (every key, no extra ones, every type), the sweep's order and
token comparison, that a malformed engine row is refused, that a failed probe gives null, the server's /report
cache and its one-at-a-time limit, and that nothing private leaks: no home directory (the real one, or the one the
report runs under), no model, drafter, cache or temp path, no other absolute path, no host name, no user name.
The model, drafters, cache, temp dir and home dir live under /private/tmp in a dir named for MARKER, outside
/Users, so only the report's own scrubbing can hide them.
ERYTH_BIN: the eryth binary (default ../../build/eryth).
"""
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from util import HAVE_MODEL, MODEL_DIR, SERVER, needs_model

BIN = os.environ.get("ERYTH_BIN") or str(SERVER.parent / "build" / "eryth")
SCHEMA = json.loads((SERVER.parent / "docs" / "report-schema.json").read_text())
MOCK = f"{sys.executable} {SERVER / 'mock_engine.py'}"
MODES = ["--exact-plain", "default", "--mtp 1", "--mtp 2", "--mtp 3", "--dflash", "--draft auto"]
TYPES = {"str": str, "bool": bool, "null": type(None), "obj": dict, "list": list}
MARKER = "SecretDrive"
# an absolute path: a '/' that starts a word and is followed by a name character (as the report's own rule)
ABS_PATH = re.compile(r"""(?:^|[\s"'`=(\[{,;:])/[\w.+@%~-]""")


def check(node, v, where="$"):
    """Raise AssertionError if v does not match schema node (docs/report-schema.json)."""
    if isinstance(node, str):
        for t in node.split("|"):
            if t == "int" and isinstance(v, int) and not isinstance(v, bool):
                return
            if t == "num" and isinstance(v, (int, float)) and not isinstance(v, bool):
                return
            if t in TYPES and isinstance(v, TYPES[t]):
                return
        raise AssertionError(f"{where}: {v!r} is not {node}")
    if isinstance(node, list):
        assert isinstance(v, list), f"{where}: not a list"
        for i, x in enumerate(v):
            check(node[0], x, f"{where}[{i}]")
        return
    if "any_of" in node:
        errs = []
        for n in node["any_of"]:
            try:
                return check(n, v, where)
            except AssertionError as e:
                errs.append(str(e))
        raise AssertionError(" / ".join(errs))
    assert isinstance(v, dict), f"{where}: {v!r} is not an object"
    if "map" in node:
        for k, x in v.items():
            check(node["map"], x, f"{where}.{k}")
        return
    assert set(v) == set(node), f"{where}: keys {sorted(v)} != {sorted(node)}"
    for k, n in node.items():
        check(n, v[k], f"{where}.{k}")


def private_terms(*dirs):
    """What must not appear in a report: home dirs, these dirs, the user and the host names."""
    terms = {str(Path.home()), os.path.realpath(Path.home()), "/Users/" + os.environ.get("USER", "?")}
    terms |= {str(d) for d in dirs} | {os.path.realpath(d) for d in dirs}
    host = socket.gethostname()
    terms |= {host, host.split(".")[0]}
    for k in ("ComputerName", "LocalHostName", "HostName"):
        r = subprocess.run(["scutil", "--get", k], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            terms.add(r.stdout.strip())
    return {t for t in terms if len(t) >= 4}


def clean_env():
    """os.environ without the MOCK_* settings other test modules leave behind"""
    return {k: v for k, v in os.environ.items() if not k.startswith("MOCK_")}


def make_model(root):
    """A model dir under root/hub (config.json, a fake safetensors file) and the drafter cache root/eryth-cache: an MTP
    head and the DFlash dir dflash2 (no weights)."""
    m = root / "hub" / "models--mlx-community--Qwen4-35B-A3B-4bit" / "snapshots" / "8f55c0174eea7d6ee46ccaefdc1b59b219800209"
    m.mkdir(parents=True)
    for f in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json", "generation_config.json"):
        if (MODEL_DIR / f).is_file():
            shutil.copy(MODEL_DIR / f, m / f)
    (m / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "quantization": {"bits": 4, "group_size": 64}}))
    (m / "model-00001-of-00001.safetensors").write_bytes(b"\0" * 4096)
    cache = root / "eryth-cache"
    (cache / "dflash2").mkdir(parents=True)
    (cache / "qwen4-35b-a3b-mtp-4bit.safetensors").write_bytes(b"mtp head")
    (cache / "dflash2" / "config.json").write_text(json.dumps({"dflash_config": {"block_size": 8}}))
    (cache / "dflash2" / "model.safetensors").write_bytes(b"dflash")
    return m, cache


def strings(v):
    """every key and string in a JSON value"""
    if isinstance(v, str):
        yield v
    elif isinstance(v, list):
        for x in v:
            yield from strings(x)
    elif isinstance(v, dict):
        for k, x in v.items():
            yield k
            yield from strings(x)


class Report(unittest.TestCase):
    def setUp(self):
        # outside /Users: a path that leaks shows up as itself, not as /Users/<user>
        self.root = Path(tempfile.mkdtemp(prefix=f"eryth-{MARKER}-", dir="/private/tmp"))
        self.home, self.tmp, self.other = self.root / "home", self.root / "tmp", self.root / "elsewhere" / "notes.txt"
        for d in (self.home, self.tmp, self.other.parent):
            d.mkdir()
        self.model, self.cache = make_model(self.root)
        self.log = self.root / "modes.log"
        self.out = self.root / "out" / "report.json"
        self.out.parent.mkdir()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def env(self, **extra):
        return dict(clean_env(), HOME=str(self.home), TMPDIR=str(self.tmp), ERYTH_CACHE=str(self.cache),
                    MOCK_LOG=str(self.log), MOCK_OTHER_PATH=str(self.other), **extra)

    def run_report(self, *args, env=None):
        r = subprocess.run([BIN, "report", "--engine", MOCK, "--model", str(self.model), "--out", str(self.out), *args],
                           capture_output=True, text=True, env=self.env(**(env or {})), cwd=self.root, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r

    def assert_private(self, text):
        for t in private_terms(self.root, self.home, self.model, self.cache, self.tmp) | {MARKER}:
            self.assertNotIn(t.lower(), text.lower(), f"the report holds {t!r}")
        paths = [s for s in strings(json.loads(text)) if ABS_PATH.search(s)]
        self.assertEqual(paths, [], "the report holds an absolute path")

    def test_schema_quick(self):
        r = self.run_report("--quick")
        rep = json.loads(r.stdout)
        check({**SCHEMA["common"], **SCHEMA["cli"]}, rep)
        self.assertEqual(json.loads(self.out.read_text()), rep, "the file holds the printed report")
        self.assertEqual(rep["report"], "eryth-report-v1")
        self.assertEqual([x["mode"] for x in rep["sweep"]["rows"]], MODES)
        self.assertEqual(rep["sweep"]["repeats"], 1)
        self.assertEqual(rep["sweep"]["prompt_tokens"], 1792)
        self.assertEqual(rep["sweep"]["prompt_sha256"],
                         "153ca78e76ac3d296beb2769dd70abc80a4f81051a8e67d6e2d786fa48171e87")
        self.assertEqual(rep["model"]["hf_repo"], "mlx-community/Qwen4-35B-A3B-4bit")
        self.assertEqual(rep["model"]["bits"], 4)
        self.assertTrue(rep["model"]["mtp"]["found"] and rep["model"]["dflash"]["found"])
        self.assertEqual(rep["model"]["mtp"]["file"], "qwen4-35b-a3b-mtp-4bit.safetensors")
        self.assertEqual(rep["model"]["mtp"]["sha256"], hashlib.sha256(b"mtp head").hexdigest())
        self.assertEqual(rep["model"]["config_sha256"], hashlib.sha256((self.model / "config.json").read_bytes()).hexdigest())
        self.assertEqual(rep["presets"]["default"], "balanced")
        for row in rep["sweep"]["rows"]:
            self.assertEqual((row["runs"], row["failed"], row["errors"]), (1, 0, []), row)
            self.assertEqual(row["tokens"], 128)
        self.assertTrue(all(row["matches_exact_plain"] for row in rep["sweep"]["rows"][1:]))
        plain = rep["sweep"]["rows"][0]
        self.assertEqual((plain["matches_exact_plain"], plain["first_diff"]), (None, None), "not compared with itself")
        self.assertIsNone(plain["acceptance"])
        self.assertEqual(self.log.read_text().split("\n")[:-1], ["--exact-plain"] + MODES, "an untimed warm-up first")
        self.assertAlmostEqual(rep["sweep"]["rows"][2]["acceptance"], 0.8)
        self.assertEqual(rep["sweep"]["rows"][5]["args"], ["--dflash", "<dflash>"])
        self.assert_private(r.stdout)

    def test_three_rounds_rotated(self):
        r = self.run_report(env={"MOCK_DIFF_MODE": "--mtp 2"})
        rep = json.loads(r.stdout)
        check({**SCHEMA["common"], **SCHEMA["cli"]}, rep)
        self.assertEqual(rep["sweep"]["repeats"], 3)
        order = self.log.read_text().split("\n")[:-1]
        n = len(MODES)
        self.assertEqual(order[0], "--exact-plain", "an untimed warm-up first")
        self.assertEqual(order[1:], [MODES[(i + k) % n] for k in range(3) for i in range(n)], "round k starts at mode k")
        rows = {x["mode"]: x for x in rep["sweep"]["rows"]}
        self.assertEqual(rows["--mtp 2"]["matches_exact_plain"], False)
        self.assertEqual(rows["--mtp 2"]["first_diff"], 5)
        self.assertTrue(rows["--mtp 1"]["matches_exact_plain"])
        self.assertTrue(all(x["runs"] == 3 and x["same_tokens_every_run"] for x in rep["sweep"]["rows"]))
        self.assertEqual(rows["default"]["decode_tps"], {"median": 180.0, "min": 180.0, "max": 180.0})
        self.assert_private(r.stdout)

    def test_bad_rows_and_failures_are_refused(self):
        r = self.run_report("--quick", env={"MOCK_BAD_ROW": "--mtp 1", "MOCK_FAIL_MODE": "--mtp 3"})
        rep = json.loads(r.stdout)
        check({**SCHEMA["common"], **SCHEMA["cli"]}, rep)
        rows = {x["mode"]: x for x in rep["sweep"]["rows"]}
        for m in ("--mtp 1", "--mtp 3"):
            self.assertEqual(rows[m]["failed"], 1, rows[m])
            self.assertIsNone(rows[m]["decode_tps"])
            self.assertTrue(rows[m]["errors"])
        self.assertIn("result row: invalid type", rows["--mtp 1"]["errors"][0])
        self.assert_private(r.stdout)

    def test_engine_text_names_no_private_path(self):
        # the review's leak: drafters outside /Users, a DFlash run that fails naming its config.json
        r = self.run_report("--quick", env={"MOCK_FAIL_PATHS": "--dflash"})
        self.assert_private(r.stdout)
        rep = json.loads(r.stdout)
        err = {x["mode"]: x for x in rep["sweep"]["rows"]}["--dflash"]["errors"]
        self.assertEqual(len(err), 1, err)
        for p in ("<dflash>/config.json", "<model>/config.json", "head <mtp>,", "<cache>/x.json", "ids <tmp>/",
                  "<tmp>/eryth-x.txt", "~/.eryth.log", "see <path>"):
            self.assertIn(p, err[0])

    def test_engine_probe_errors_are_scrubbed(self):
        flag = self.root / "fail"
        flag.touch()
        r = self.run_report("--quick", env={"MOCK_DRAFTERS_FAIL": str(flag)})
        self.assert_private(r.stdout)
        errs = json.loads(r.stdout)["machine"]["probe_errors"]
        self.assertTrue(any("cannot read <model>/config.json" in e for e in errs), errs)

    def test_a_failed_gpu_probe_is_null(self):
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        (bin_dir / "ioreg").write_text("#!/bin/sh\necho 'ioreg: cannot read the registry' >&2\nexit 1\n")
        (bin_dir / "ioreg").chmod(0o755)
        r = self.run_report("--quick", env={"PATH": f"{bin_dir}:{os.environ['PATH']}"})
        rep = json.loads(r.stdout)
        check({**SCHEMA["common"], **SCHEMA["cli"]}, rep)
        self.assertIsNone(rep["machine"]["gpu_busy_processes"], "a failed probe is not an idle GPU")
        errs = [e for e in rep["machine"]["probe_errors"] if e.startswith("gpu_busy_processes")]
        self.assertEqual([e.split(":")[0] for e in errs], ["gpu_busy_processes (start)", "gpu_busy_processes (end)"])
        self.assert_private(r.stdout)

    def test_no_dflash_no_dflash_rows(self):
        shutil.rmtree(self.cache / "dflash2")
        rep = json.loads(self.run_report("--quick").stdout)
        self.assertEqual([x["mode"] for x in rep["sweep"]["rows"]], MODES[:5])
        self.assertFalse(rep["model"]["dflash"]["found"])

    def server(self, **env):
        """Starts `eryth server` on the mock engine and waits until it answers; returns (process, GET function)."""
        port = _free_port()
        p = subprocess.Popen([BIN, "server", "--engine", MOCK, "--model", str(self.model), "--port", str(port)],
                             env=self.env(**env), cwd=self.root,
                             stderr=None if os.environ.get("ERYTH_TEST_LOG") else subprocess.DEVNULL)
        self.addCleanup(lambda: (p.terminate(), p.wait(10)))

        def get(path):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=30) as r:
                    return r.status, r.read().decode()
            except urllib.error.HTTPError as e:
                return e.code, e.read().decode()
        for _ in range(600):
            self.assertIsNone(p.poll(), "the server exited")
            try:
                if get("/health")[0] == 200:
                    return p, get
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.05)
        self.fail("the server did not load")

    @needs_model
    def test_server_report(self):
        _, get = self.server()
        code, body = get("/report")
        self.assertEqual(code, 200, body)
        rep = json.loads(body)
        check({**SCHEMA["common"], **SCHEMA["server"]}, rep)
        self.assertEqual(rep["model"]["hf_repo"], "mlx-community/Qwen4-35B-A3B-4bit")
        self.assertEqual(rep["model"]["dflash"]["dir"], "dflash2")
        self.assert_private(body)

    @needs_model
    def test_server_keeps_only_a_good_model_section(self):
        flag = self.root / "fail"
        flag.touch()
        _, get = self.server(MOCK_DRAFTERS_FAIL=str(flag))
        drafters_err = lambda rep: [e for e in rep["machine"]["probe_errors"] if e.startswith("drafters --list")]
        for _ in range(2):  # the failure is reported again, not kept
            rep = json.loads(get("/report")[1])
            self.assertEqual(len(drafters_err(rep)), 1, rep["machine"]["probe_errors"])
            self.assertFalse(rep["model"]["dflash"]["found"])
        flag.unlink()
        rep = json.loads(get("/report")[1])
        self.assertEqual(drafters_err(rep), [])
        self.assertTrue(rep["model"]["dflash"]["found"])
        flag.touch()  # a good section is kept: the engine is not asked again
        rep = json.loads(get("/report")[1])
        self.assertEqual(drafters_err(rep), [])
        self.assertTrue(rep["model"]["dflash"]["found"])
        self.assert_private(json.dumps(rep))

    @needs_model
    def test_server_makes_one_report_at_a_time(self):
        _, get = self.server()
        got = []
        ts = [threading.Thread(target=lambda: got.append(get("/report"))) for _ in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(sorted(c for c, _ in got), [200, 503], [b[:200] for _, b in got])
        busy = json.loads(next(b for c, b in got if c == 503))
        self.assertEqual(busy["error"]["type"], "unavailable_error")
        self.assertEqual(get("/report")[0], 200, "free again once the first is done")


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


if __name__ == "__main__":
    unittest.main()
