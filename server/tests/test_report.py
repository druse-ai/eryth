"""`eryth report` and the server's GET /report against mock_engine.py: no GPU, no weights.

Checks the JSON against docs/report-schema.json (every key, no extra ones, every type), the sweep's order and
token comparison, Muse Glimmer's modes, prompt and exactness claims (and that the real binary's Glimmer CLI takes
every mode's flags), that a malformed engine row is refused, that a failed probe gives null, the server's /report
cache and its one-at-a-time limit, and that nothing private leaks: no home directory (the real one, or the one the
report runs under), no model, drafter, cache or temp path, no host or user name, and none of the roots absolute
paths start with here (LEAKS). The model, drafters, cache, temp dir and home dir live under /private/tmp in a dir
named for MARKER, outside /Users, and every other path the mock engine prints (MOCK_LEAK_FORMS) names MARKER, so the
leak check shares nothing with the scrubber's rules: it looks for those names anywhere in the text. A name of 3
characters or fewer (a host "m5") is looked for as a whole word, with its case, in the free-text fields (the ones
not in STRUCTURED). A name that can't be looked up is a visible skip.
ERYTH_BIN: the eryth binary (default ../../build/eryth).
"""
import hashlib
import json
import os
import pwd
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

from util import GLIMMER_MODEL_DIR, HAVE_MODEL, MODEL_DIR, SERVER, needs_glimmer, needs_model

BIN = os.environ.get("ERYTH_BIN") or str(SERVER.parent / "build" / "eryth")
SCHEMA = json.loads((SERVER.parent / "docs" / "report-schema.json").read_text())
MOCK = f"{sys.executable} {SERVER / 'mock_engine.py'}"
MODES = ["--exact-plain", "default", "--mtp 1", "--mtp 2", "--mtp 3", "--dflash", "--draft auto"]
TYPES = {"str": str, "bool": bool, "null": type(None), "obj": dict, "list": list}
WARMUPS = ["--exact-plain", "--mtp 1", "--dflash"]
GLIMMER_MODES = ["plain", "--dflash", "--dflash --pld 0", "--dflash --fast-verify 0"]


def host_gpu_gaps():
    """The machine probes this host cannot answer, found without the report's code: on a Mac with an Apple GPU
    (an AGX accelerator in the IO registry and a GPU core count in system_profiler) there are none; a virtual machine's
    paravirtual GPU has neither, so its report has no GPU core count and no GPU client list."""
    reg = subprocess.run(["ioreg", "-r", "-c", "IOAccelerator", "-d", "1"], capture_output=True, text=True).stdout
    prof = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True).stdout
    agx, cores = "AGXAccelerator" in reg, re.search(r"Total Number of Cores: \d+", prof) is not None
    return set() if agx and cores else {*([] if cores else ["gpu_cores"]), *([] if agx else ["gpu_busy_processes"])}
GLIMMER_WARMUPS = ["plain", "--dflash"]
GLIMMER = "Muse-Glimmer-1.5-30B-INT4"
# config.json of meta-models/Muse-Glimmer-1.5-30B-INT4, the fields the report reads
GLIMMER_CONFIG = {"model_type": "muse_glimmer", "architectures": ["MuseGlimmerForConditionalGeneration"],
                  "quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256},
                  "text_config": {"model_type": "muse_glimmer_text", "num_hidden_layers": 52, "hidden_size": 6656,
                                  "vocab_size": 202048}}
MARKER = "SecretDrive"
# where the absolute paths of a Mac start: none may appear anywhere in a report
LEAKS = ("/Volumes/", "/private/", "/Users/", "/var/folders/", "/tmp/", "models--", "snapshots/")
# the fields eryth writes itself from probes and constants (docs/report.md#privacy): a short name may stay there
STRUCTURED = {"report", "eryth.version", "eryth.commit", "eryth.install", "machine.model_id", "machine.chip",
              "machine.macos", "machine.power", "machine.thermal_start", "machine.thermal_end", "model.hf_repo",
              "model.revision", "model.config_sha256", "model.mtp.sha256", "model.dflash.config_sha256",
              "model.dflash.sha256", "sweep.prompt", "sweep.prompt_sha256", "sweep.rule", "sweep.rows.*.mode",
              "sweep.rows.*.args.*", "sweep.rows.*.tokens_sha256"}
KEEP = ("keep: tok/s 1/2 ~2/3 ~1/2 ~10/s (~3/4) draft/verify accepted/drafted v0.1/0.2 eryth/0.4.1 application/json "
        "mlx-community/Qwen4 https://huggingface.co/mlx-community https://github.com/druse-ai/eryth "
        "url=https://github.com/druse-ai/eryth")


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


def private_names():
    """The user's and the machine's names: [(what, name or None when it can't be looked up)]."""
    host = socket.gethostname()
    names = [("user", os.environ.get("USER")), ("user", pwd.getpwuid(os.getuid()).pw_name), ("host", host),
             ("host", host.split(".")[0])]
    for k in ("ComputerName", "LocalHostName"):
        r = subprocess.run(["scutil", "--get", k], capture_output=True, text=True)
        names.append((k, r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None))
    return names


def strings(v, at=()):
    """(dotted path, '*' for a list item; text) for every string value of a report"""
    if isinstance(v, str):
        yield ".".join(at), v
    elif isinstance(v, list):
        for x in v:
            yield from strings(x, at + ("*",))
    elif isinstance(v, dict):
        for k, x in v.items():
            yield from strings(x, at + (k,))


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


def make_glimmer(root, hf=False):
    """A Muse Glimmer model dir (config.json, the tokenizer files when setup.sh fetched them, a fake safetensors
    file) and its DFlash 2 drafter: beside it as <model>-assistant (models/meta-models/...), or with hf in the
    Hugging Face cache layout, the drafter then in the drafter cache root/eryth-cache/glimmer/dflash2."""
    if hf:
        m = root / "hub" / f"models--meta-models--{GLIMMER}" / "snapshots" / "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
        drafter = root / "eryth-cache" / "glimmer" / "dflash2"
    else:
        m = root / "models" / "meta-models" / GLIMMER
        drafter = m.parent / f"{GLIMMER}-assistant"
    m.mkdir(parents=True)
    for f in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json", "generation_config.json"):
        if (GLIMMER_MODEL_DIR / f).is_file():
            shutil.copy(GLIMMER_MODEL_DIR / f, m / f)
    (m / "config.json").write_text(json.dumps(GLIMMER_CONFIG))
    (m / "model-00001-of-00004.safetensors").write_bytes(b"\0" * 4096)
    drafter.mkdir(parents=True)
    (drafter / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"], "hidden_size": 6656,
                                                      "vocab_size": 202048}))
    (drafter / "model.safetensors").write_bytes(b"dflash 2 for glimmer")
    return m, drafter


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

    def assert_machine_probes(self, errs):
        """No machine probe error on an Apple GPU Mac; elsewhere only the GPU probes the host itself cannot answer."""
        gaps = host_gpu_gaps()
        if not gaps:
            self.assertEqual(errs, [])
        for e in errs:
            self.assertIn(re.split(r"[ :]", e, maxsplit=1)[0], gaps, errs)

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
        low = text.lower()
        dirs = (self.root, self.home, self.model, self.cache, self.tmp)
        terms = {str(Path.home()), os.path.realpath(Path.home()), MARKER, *LEAKS}
        terms |= {str(d) for d in dirs} | {os.path.realpath(d) for d in dirs}
        for t in terms:
            self.assertNotIn(t.lower(), low, f"the report holds {t!r}")
        free = [s for at, s in strings(json.loads(text)) if at not in STRUCTURED]
        for what, n in private_names():
            with self.subTest(name=what):
                if not n:
                    print(f"\nSKIP: {what} is not set on this Mac: not looked for in the report", file=sys.stderr)
                    self.skipTest(f"{what} is not set")
                if len(n) > 3:
                    self.assertNotIn(n.lower(), low, f"the report holds the {what} {n!r}")
                else:
                    word = re.compile(rf"(?<![\w-]){re.escape(n)}(?![\w-])")
                    hits = [s for s in free if word.search(s)]
                    self.assertEqual(hits, [], f"free text holds the {what} {n!r}")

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
        self.assertEqual(self.log.read_text().split("\n")[:-1], WARMUPS + MODES, "an untimed warm-up per drafter first")
        self.assertAlmostEqual(rep["sweep"]["rows"][2]["acceptance"], 0.8)
        self.assertEqual(rep["sweep"]["rows"][2]["tokens_per_round"], 2.54, "127 tokens in 50 rounds")
        self.assertIsNone(plain["tokens_per_round"])
        self.assertEqual(rep["model"]["shape"], {"layers": None, "hidden_size": None, "vocab_size": None, "experts": None})
        self.assertEqual(rep["sweep"]["rows"][5]["args"], ["--dflash", "<dflash>"])
        self.assert_private(r.stdout)

    def test_three_rounds_rotated(self):
        r = self.run_report(env={"MOCK_DIFF_MODE": "--mtp 2"})
        rep = json.loads(r.stdout)
        check({**SCHEMA["common"], **SCHEMA["cli"]}, rep)
        self.assertEqual(rep["sweep"]["repeats"], 3)
        order = self.log.read_text().split("\n")[:-1]
        n = len(MODES)
        self.assertEqual(order[:3], WARMUPS, "an untimed warm-up per drafter first")
        rounds = [MODES[(i + k) % n] for k in range(3) for i in range(n)]
        self.assertEqual(order[3:], rounds, "round k starts at mode k")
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

    def test_a_failed_warm_up_is_reported(self):
        r = self.run_report("--quick", env={"MOCK_FAIL_ONCE": "--dflash"})
        rep = json.loads(r.stdout)
        check({**SCHEMA["common"], **SCHEMA["cli"]}, rep)
        self.assertEqual(self.log.read_text().split("\n")[:-1], WARMUPS + MODES)
        row = {x["mode"]: x for x in rep["sweep"]["rows"]}["--dflash"]
        self.assertEqual((row["runs"], row["failed"]), (1, 0), "the warm-up is not a timed run")
        self.assertEqual(row["errors"], ["warm-up: exit 1: [eryth] model <model> / eryth: warm-up failed"])
        self.assert_private(r.stdout)

    def test_engine_text_names_no_private_path(self):
        # the review's leak: drafters outside /Users, a DFlash run that fails naming its config.json
        r = self.run_report("--quick", env={"MOCK_FAIL_PATHS": "--dflash"})
        self.assert_private(r.stdout)
        rep = json.loads(r.stdout)
        err = {x["mode"]: x for x in rep["sweep"]["rows"]}["--dflash"]["errors"]
        self.assertEqual(len(err), 2, err)
        self.assertEqual(err[0], "warm-up: " + err[1], "its warm-up failed the same way")
        for p in ("<dflash>/config.json", "<model>/config.json", "head <mtp>,", "<cache>/x.json", "ids <tmp>/",
                  "<tmp>/eryth-x.txt", "log ~/<path>,", "see <path>;", "The file \u201c<path>\u201d couldn\u2019t",
                  "{NSFilePath=<path>, NSURL=file:<path>}", "prefs <path>"):
            self.assertIn(p, err[1])

    def test_every_leak_form_is_hidden(self):
        # paths glued to words, encoded, relative, after a placeholder, ~user, URLs; the names; then KEEP
        r = self.run_report("--quick", env={"MOCK_LEAK_FORMS": "--mtp 2", "MOCK_SECRET": MARKER})
        self.assert_private(r.stdout)
        err = {x["mode"]: x for x in json.loads(r.stdout)["sweep"]["rows"]}["--mtp 2"]["errors"][0]
        self.assertIn(KEEP, err, "text that names no path stays")
        self.assertIn("<tmp>/<path> <model>/<path> ~/<path> http:<path> smb:<path> then afp:<path> and vnc:<path> end",
                      err, "a path never takes the words after it")
        self.assertIn("as <user>;", err)
        for url in ("https://github.com/<path>", "https://huggingface.co/<path>"):
            self.assertIn(url, err)

    def fake_scutil(self, message):
        """env: a PATH whose scutil prints message (the shell expands $2, the name asked for) and exits 1"""
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        (bin_dir / "scutil").write_text(f'#!/bin/sh\necho "{message}" >&2\nexit 1\n')
        (bin_dir / "scutil").chmod(0o755)
        return {"PATH": f"{bin_dir}:{os.environ['PATH']}"}

    def test_a_failed_name_lookup_withholds_free_text(self):
        # a name that cannot be looked up cannot be taken out, so no free text is shown
        r = self.run_report("--quick", env=self.fake_scutil("scutil: cannot reach configd"))
        rep = json.loads(r.stdout)
        check({**SCHEMA["common"], **SCHEMA["cli"]}, rep)
        said = [f"names: {k} failed, so free text is withheld" for k in ("ComputerName", "LocalHostName")]
        self.assertEqual(rep["machine"]["probe_errors"][-2:], said)
        free = {s for at, s in strings(rep) if at not in STRUCTURED}
        self.assertEqual(free - set(said), {"<withheld>"})
        self.assertEqual(rep["model"]["hf_repo"], "mlx-community/Qwen4-35B-A3B-4bit", "eryth's own fields stay")

    def test_an_unset_name_is_not_a_failed_lookup(self):
        rep = json.loads(self.run_report("--quick", env=self.fake_scutil("$2: not set")).stdout)
        self.assertEqual([e for e in rep["machine"]["probe_errors"] if e.startswith("names:")], [])
        self.assertEqual(rep["model"]["mtp"]["file"], "qwen4-35b-a3b-mtp-4bit.safetensors")

    def test_the_errors_of_get_report_are_documented(self):
        self.assertEqual(SCHEMA["error"], {"error": {"code": "int", "message": "str", "type": "str"}})
        doc = (SERVER.parent / "docs" / "server.md").read_text()
        bullet = doc[doc.index("`GET /report`:"):doc.index("`GET /health`")]
        for said in ("503", "unavailable_error", "504", "timeout_error"):
            self.assertIn(said, bullet)

    def test_a_relative_model_dir_is_not_named(self):
        # --model ../<dir named for MARKER>/hub/models--.../snapshots/<rev>, from another dir
        shutil.rmtree(self.root / "hub")
        shutil.rmtree(self.cache)
        self.model, self.cache = make_model(self.root / f"work-{MARKER}")
        cwd = self.root / "cwd"
        cwd.mkdir()
        rel = os.path.relpath(self.model, cwd)
        self.assertTrue(rel.startswith(f"../work-{MARKER}/hub/models--"), rel)
        r = subprocess.run([BIN, "report", "--engine", MOCK, "--model", rel, "--out", str(self.out), "--quick"],
                           capture_output=True, text=True, env=self.env(MOCK_FAIL_MODE="--mtp 1"), cwd=cwd, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assert_private(r.stdout)
        rep = json.loads(r.stdout)
        self.assertEqual(rep["model"]["hf_repo"], "mlx-community/Qwen4-35B-A3B-4bit")
        self.assertEqual(rep["presets"]["settings"]["why"]["draft"], "MTP head found in <model>")
        err = {x["mode"]: x for x in rep["sweep"]["rows"]}["--mtp 1"]["errors"]
        self.assertTrue(err and err[-1].endswith("cannot open <model>/model.safetensors"), err)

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

    def test_own_children_are_not_other_gpu_processes(self):
        # fake ps and ioreg: this process (the parent of both), a child of it and another process, each using the
        # whole GPU between two samples; only the other one is reported
        bin_dir, calls = self.root / "bin", self.root / "ioreg-calls"
        bin_dir.mkdir()
        client = ("<dict><key>IOUserClientCreator</key><string>pid {pid}, {name}</string><key>AppUsage</key><array>"
                  "<dict><key>accumulatedGPUTime</key><integer>$t</integer></dict></array></dict>")
        clients = "".join(client.format(pid=p, name=n) for p, n in
                          (("$PPID", "eryth"), (424242, "eryth-child"), (434343, "OtherApp")))
        (bin_dir / "ioreg").write_text(
            f"#!/bin/sh\nn=$(( $(cat '{calls}' 2>/dev/null || echo 0) + 1 ))\necho $n > '{calls}'\n"
            f"t=$((n * 1000000000))\ncat <<EOF\n<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
            f"<plist version=\"1.0\"><array>{clients}</array></plist>\nEOF\n")
        (bin_dir / "ps").write_text("#!/bin/sh\nprintf '%s 1\\n424242 %s\\n434343 1\\n' $PPID $PPID\n")
        for f in ("ioreg", "ps"):
            (bin_dir / f).chmod(0o755)
        r = self.run_report("--quick", env={"PATH": f"{bin_dir}:{os.environ['PATH']}"})
        rep = json.loads(r.stdout)
        self.assertEqual(rep["machine"]["gpu_busy_processes"], ["OtherApp"], rep["machine"]["probe_errors"])
        self.assertEqual(int(calls.read_text()), 4, "two samples at the start, two at the end")

    def test_a_failed_size_is_null(self):
        (self.model / "model-00002-of-00002.safetensors").symlink_to(self.root / "gone.safetensors")
        r = self.run_report("--quick")
        rep = json.loads(r.stdout)
        check({**SCHEMA["common"], **SCHEMA["cli"]}, rep)
        self.assertIsNone(rep["model"]["weights_gb"], "a size that could not be read is not 0")
        errs = [e for e in rep["machine"]["probe_errors"] if e.startswith("model: size of")]
        self.assertEqual(len(errs), 1, rep["machine"]["probe_errors"])
        self.assert_private(r.stdout)

    def test_no_dflash_no_dflash_rows(self):
        shutil.rmtree(self.cache / "dflash2")
        rep = json.loads(self.run_report("--quick").stdout)
        self.assertEqual([x["mode"] for x in rep["sweep"]["rows"]], MODES[:5])
        self.assertEqual(self.log.read_text().split("\n")[:-1], WARMUPS[:2] + MODES[:5])
        self.assertFalse(rep["model"]["dflash"]["found"])

    def glimmer_report(self, *args, hf=False, **env):
        """`eryth report --quick` on a Muse Glimmer model dir: (report, model dir, drafter dir)"""
        shutil.rmtree(self.cache)
        self.model, drafter = make_glimmer(self.root, hf)
        r = self.run_report("--quick", *args, env=env)
        rep = json.loads(r.stdout)
        check({**SCHEMA["common"], **SCHEMA["cli"]}, rep)
        self.assert_private(r.stdout)
        return rep, drafter

    def test_glimmer_modes_prompt_and_exactness(self):
        # a GPU with tensor ops: the default verify is not bit-identical, --fast-verify 0 is
        rep, drafter = self.glimmer_report(MOCK_NAX="1")
        sw = rep["sweep"]
        self.assertEqual([x["mode"] for x in sw["rows"]], GLIMMER_MODES)
        self.assertEqual(self.log.read_text().split("\n")[:-1], GLIMMER_WARMUPS + GLIMMER_MODES)
        self.assertEqual(sw["prompt"], "eryth-prompts-v1 2K (Muse Glimmer tokenizer)")
        self.assertEqual((sw["prompt_tokens"], sw["prompt_sha256"]),
                         (1792, "13bec8cd68e5a053ddb75b5ae0c5a662cfefb22394ea21ed9fa850d4244a8e73"),
                         "Glimmer's own ids (tools/prompt_set/glimmer_manifest.json)")
        rows = {x["mode"]: x for x in sw["rows"]}
        self.assertEqual({m: x["claims_exact"] for m, x in rows.items()},
                         {"plain": True, "--dflash": False, "--dflash --pld 0": False, "--dflash --fast-verify 0": True})
        self.assertEqual({x["draft"] for x in sw["rows"][1:]}, {"dflash"})
        self.assertEqual((rows["plain"]["draft"], rows["plain"]["args"]), ("none", []))
        self.assertEqual(rows["--dflash --fast-verify 0"]["args"], ["--dflash", "<dflash>", "--fast-verify", "0"])
        for x in sw["rows"]:
            self.assertEqual((x["runs"], x["failed"], x["errors"], x["preset"]), (1, 0, [], "none"), x)
            self.assertIsNone(x["acceptance"], "Glimmer's row has no drafted and accepted totals")
        self.assertTrue(all(x["matches_exact_plain"] for x in sw["rows"][1:]))
        self.assertEqual(rows["--dflash"]["tokens_per_round"], 5.08, "127 tokens in 25 rounds")
        self.assertIsNone(rows["plain"]["tokens_per_round"])
        m = rep["model"]
        self.assertEqual((m["model_type"], m["bits"], m["group_size"], m["hf_repo"]), ("muse_glimmer", 4, 256, None))
        self.assertEqual(m["shape"], {"layers": 52, "hidden_size": 6656, "vocab_size": 202048, "experts": None})
        self.assertEqual(m["mtp"], {"found": False, "builtin": False, "file": None, "sha256": None})
        self.assertEqual((m["dflash"]["found"], m["dflash"]["dir"]), (True, f"{GLIMMER}-assistant"))
        self.assertEqual(m["dflash"]["sha256"], hashlib.sha256(b"dflash 2 for glimmer").hexdigest())
        self.assertEqual(rep["presets"], {"default": "none", "settings": None, "all": {}}, "Glimmer has no presets")
        self.assert_machine_probes(rep["machine"]["probe_errors"])

    def test_glimmer_in_the_hugging_face_cache(self):
        # no tensor ops: every mode verifies bit-identically; the repo id stays, the drafter is the cache's
        rep, _ = self.glimmer_report(hf=True)
        self.assertEqual((rep["model"]["hf_repo"], rep["model"]["revision"]),
                         (f"meta-models/{GLIMMER}", "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"))
        self.assertEqual(rep["model"]["dflash"]["dir"], "dflash2")
        self.assertTrue(all(x["claims_exact"] for x in rep["sweep"]["rows"]))
        self.assertEqual([x["mode"] for x in rep["sweep"]["rows"]], GLIMMER_MODES)

    def test_glimmer_without_its_drafter_runs_plain_only(self):
        self.model, drafter = make_glimmer(self.root)
        shutil.rmtree(drafter)
        rep = json.loads(self.run_report("--quick").stdout)
        self.assertEqual([x["mode"] for x in rep["sweep"]["rows"]], ["plain"])
        self.assertEqual(self.log.read_text().split("\n")[:-1], ["plain", "plain"])
        self.assertFalse(rep["model"]["dflash"]["found"])

    def test_a_bad_glimmer_row_is_refused(self):
        rep, _ = self.glimmer_report(MOCK_BAD_ROW="--dflash --pld 0", MOCK_FAIL_MODE="--dflash --fast-verify 0")
        rows = {x["mode"]: x for x in rep["sweep"]["rows"]}
        for m in ("--dflash --pld 0", "--dflash --fast-verify 0"):
            self.assertEqual((rows[m]["failed"], rows[m]["decode_tps"], rows[m]["claims_exact"]), (1, None, None), rows[m])
        self.assertIn("result row: invalid type", rows["--dflash --pld 0"]["errors"][0])
        self.assertTrue(rows["--dflash --fast-verify 0"]["errors"][0].endswith("cannot open <model>/model.safetensors"))

    def test_the_glimmer_cli_takes_every_mode(self):
        # the real binary (not the mock): Muse Glimmer's CLI parses every mode's flags, then stops at the config.json
        # check (no GPU work); a flag it does not take stops it with "unknown arg" first, as --exact-plain shows
        rep, drafter = self.glimmer_report()
        ids = self.root / "ids.txt"
        ids.write_text("1 2 3\n")
        def cli(args):
            r = subprocess.run([BIN, "--model", str(self.model), "--ids", str(ids), "--gen", "128", *args, "--out",
                                str(self.root / "tok.txt")], capture_output=True, text=True, timeout=60)
            self.assertNotEqual(r.returncode, 0)
            return r.stderr
        for row in rep["sweep"]["rows"]:
            args = [str(drafter) if a == "<dflash>" else a for a in row["args"]]
            err = cli(args)
            self.assertNotIn("unknown arg", err, row["mode"])
            self.assertIn("text_config.intermediate_size missing", err, row["mode"])
        self.assertIn("unknown arg --exact-plain", cli(["--exact-plain"]))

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

    @needs_glimmer
    def test_server_report_for_glimmer(self):
        shutil.rmtree(self.cache)
        self.model, _ = make_glimmer(self.root)
        shutil.copy(GLIMMER_MODEL_DIR / "config.json", self.model / "config.json")  # the checkpoint's own
        _, get = self.server()
        code, body = get("/report")
        self.assertEqual(code, 200, body)
        rep = json.loads(body)
        check({**SCHEMA["common"], **SCHEMA["server"]}, rep)
        self.assertEqual((rep["model"]["model_type"], rep["model"]["dflash"]["dir"]), ("muse_glimmer", f"{GLIMMER}-assistant"))
        self.assertEqual(rep["model"]["shape"], {"layers": 52, "hidden_size": 6656, "vocab_size": 202048, "experts": None})
        self.assertEqual((rep["model"]["bits"], rep["model"]["group_size"]), (4, 256))
        self.assertEqual(rep["presets"]["default"], "none")
        self.assert_machine_probes(rep["machine"]["probe_errors"])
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
    def test_server_does_not_keep_a_failed_size(self):
        gone = self.model / "model-00002-of-00002.safetensors"
        gone.symlink_to(self.root / "gone.safetensors")
        _, get = self.server()
        for _ in range(2):
            rep = json.loads(get("/report")[1])
            self.assertIsNone(rep["model"]["weights_gb"])
            self.assertTrue(any(e.startswith("model: size of") for e in rep["machine"]["probe_errors"]))
        gone.unlink()
        rep = json.loads(get("/report")[1])
        self.assertEqual(rep["model"]["weights_gb"], 0.0)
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
        check(SCHEMA["error"], busy)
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
