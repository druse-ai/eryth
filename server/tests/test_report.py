"""`eryth report` and the server's GET /report against mock_engine.py: no GPU, no weights.

Checks the JSON against docs/report-schema.json (every key, no extra ones, every type), the sweep's order and
token comparison, that a malformed engine row is refused, and that nothing private leaks: no home directory (the
real one, or the one the report runs under), no model path, no host name, no user name.
ERYTH_BIN: the eryth binary (default ../../build/eryth).
"""
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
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


def make_model(root, dflash=True):
    """A model dir under root: config.json, a fake safetensors file, an MTP head and a DFlash dir (no weights)."""
    m = root / "models--mlx-community--Qwen4-35B-A3B-4bit" / "snapshots" / "8f55c0174eea7d6ee46ccaefdc1b59b219800209"
    m.mkdir(parents=True)
    for f in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json", "generation_config.json"):
        if (MODEL_DIR / f).is_file():
            shutil.copy(MODEL_DIR / f, m / f)
    (m / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "quantization": {"bits": 4, "group_size": 64}}))
    (m / "model-00001-of-00001.safetensors").write_bytes(b"\0" * 4096)
    (m / "mtp").mkdir()
    (m / "mtp" / "qwen4-35b-a3b-mtp-4bit.safetensors").write_bytes(b"mtp head")
    if dflash:
        (m / "dflash").mkdir()
        (m / "dflash" / "config.json").write_text(json.dumps({"dflash_config": {"block_size": 8}}))
        (m / "dflash" / "model.safetensors").write_bytes(b"dflash")
    return m


class Report(unittest.TestCase):
    def setUp(self):
        (SERVER / ".scratch").mkdir(exist_ok=True)
        # the report runs with HOME set to this dir, and the model under it: a path that leaks shows up
        self.home = Path(tempfile.mkdtemp(prefix="report-", dir=SERVER / ".scratch"))
        self.model = make_model(self.home)
        self.log = self.home / "modes.log"
        self.out = self.home / "out" / "report.json"
        self.out.parent.mkdir()

    def tearDown(self):
        shutil.rmtree(self.home, ignore_errors=True)

    def run_report(self, *args, env=None):
        e = dict(clean_env(), HOME=str(self.home), MOCK_LOG=str(self.log), **(env or {}))
        r = subprocess.run([BIN, "report", "--engine", MOCK, "--model", str(self.model), "--out", str(self.out), *args],
                           capture_output=True, text=True, env=e, cwd=self.home, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r

    def assert_private(self, text):
        for t in private_terms(self.home, self.model):
            self.assertNotIn(t.lower(), text.lower(), f"the report holds {t!r}")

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
            self.assertTrue(row["matches_exact_plain"], row)
            self.assertEqual(row["tokens"], 128)
        plain = rep["sweep"]["rows"][0]
        self.assertIsNone(plain["acceptance"])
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
        self.assertEqual(order, [MODES[(i + k) % n] for k in range(3) for i in range(n)], "round k starts at mode k")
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

    def test_no_dflash_no_dflash_rows(self):
        shutil.rmtree(self.model / "dflash")
        rep = json.loads(self.run_report("--quick").stdout)
        self.assertEqual([x["mode"] for x in rep["sweep"]["rows"]], MODES[:5])
        self.assertFalse(rep["model"]["dflash"]["found"])

    @needs_model
    def test_server_report(self):
        port = _free_port()
        e = dict(clean_env(), HOME=str(self.home))
        p = subprocess.Popen([BIN, "server", "--engine", MOCK, "--model", str(self.model), "--port", str(port)],
                             env=e, cwd=self.home, stderr=None if os.environ.get("ERYTH_TEST_LOG") else subprocess.DEVNULL)
        try:
            body = None
            for _ in range(600):
                self.assertIsNone(p.poll(), "the server exited")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/report", timeout=30) as r:
                        body = r.read().decode()
                        break
                except (urllib.error.URLError, OSError):
                    time.sleep(0.05)
            self.assertIsNotNone(body)
            rep = json.loads(body)
            check({**SCHEMA["common"], **SCHEMA["server"]}, rep)
            self.assertEqual(rep["model"]["hf_repo"], "mlx-community/Qwen4-35B-A3B-4bit")
            self.assert_private(body)
        finally:
            p.terminate()
            p.wait(10)


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


if __name__ == "__main__":
    unittest.main()
