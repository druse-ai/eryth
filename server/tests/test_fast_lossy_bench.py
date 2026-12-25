"""tools/bench/fast_lossy.sh's own checks, on a made-up engine (no GPU, no weights): `grid`, `quality` and `energy` fail when a
config that asks for a relaxed acceptance margin gives a row that is not lossy (it would compare balanced with itself),
and `repeat` runs a prompt that wraps the DFlash drafter's 2,048-slot KV ring. `repeat` also runs with the real
tools/lossy_repeat.py on a made-up engine whose drafts, or tokens, depend on how the prompt was split."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# LOSSY: whether a run that asks for a margin is lossy (the real engine's fast-lossy is not at 8 bits, for example)
ENGINE = """#!/bin/bash
[[ $1 == presets ]] && exit 0
out= tag= lossy=false
while (( $# )); do
  case $1 in
    --out) out=$2; shift ;; --tag) tag=$2; shift ;;
    --tf) echo '{"top1_eq_tf": 256, "rows": 256}'; exit 0 ;;
    --preset) [[ $2 == fast-lossy ]] && lossy=$LOSSY; shift ;;
    --fast-accept) [[ $2 == 0 ]] && lossy=false || lossy=true; shift ;;
  esac
  shift
done
[[ -z $out ]] || echo 1 2 3 > "$out"
echo "{\\"tag\\": \\"$tag\\", \\"decode_tps\\": 1, \\"settings\\": {\\"lossy\\": $lossy}}"
"""
ROWLIB = """row() { shift; "$@" >> "$RESULTS"; }
"""

# `eryth` and `eryth serve` for tools/lossy_repeat.py: a reply is a function of the tokens in the state. After a prefill
# in more than one call the run's preset in SPLIT_COUNTS keeps fewer drafts, and the one in SPLIT_IDS gives other tokens.
# LOSSY_FIELD replaces settings.lossy of the command it names ("cli null"; "serve" alone: no such field).
SERVE = """#!%s
import json, os, sys
arg = lambda name: sys.argv[sys.argv.index(name) + 1]
if sys.argv[1] == "presets":
    sys.exit(0)
preset = arg("--preset")
settings = {"lossy": preset == "fast-lossy" or "--fast-accept" in sys.argv, "draft": "mtp", "draft_max": 2}
where, _, value = os.environ.get("LOSSY_FIELD", "").partition(" ")
if where == ("serve" if sys.argv[1] == "serve" else "cli"):
    del settings["lossy"]
    settings.update({"lossy": json.loads(value)} if value else {})
if sys.argv[1] != "serve":
    open(arg("--out"), "w").write("1 2 3")
    print(json.dumps({"preset": preset, "settings": settings}))
    sys.exit(0)
state, saved = ([], 0), {}  # the tokens, and in how many calls they were prefilled
for line in sys.stdin:
    q, r = json.loads(line), {"ok": True}
    ids, calls = state
    if q["cmd"] == "info":
        r.update(preset=preset, mtp=True, dflash=None, settings=settings)
    elif q["cmd"] == "reset":
        state = ([], 0)
    elif q["cmd"] == "prefill":
        state = (ids + q["ids"], calls + 1)
    elif q["cmd"] == "snapshot":
        saved[q["name"]] = state
    elif q["cmd"] == "restore":
        state = saved[q["name"]]
    elif q["cmd"] == "generate":
        n, split = q["max_tokens"], calls > 1
        new = [(sum(ids) + 7 * i + (split and preset == os.environ.get("SPLIT_IDS"))) %% 1000 for i in range(n)]
        kept = n // 2 - (split and preset == os.environ.get("SPLIT_COUNTS"))
        state = (ids + new, calls)
        r.update(ids=new, draft="mtp", drafted_at=[n], accepted_at=[kept], predicted_n=n, predicted_ms=1, predicted_tps=1)
    print(json.dumps(r), flush=True)
""" % sys.executable


class TestFastLossyBench(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for d in ("tools/bench", "build", "prompts"):
            (self.root / d).mkdir(parents=True)
        for f in ("fast_lossy.sh", "locks.inc"):
            shutil.copy(ROOT / "tools/bench" / f, self.root / "tools/bench" / f)
        for f in ("gpu_queue.inc", "gpu_queue.py", "job_record.py"):
            shutil.copy(ROOT / "tools" / f, self.root / "tools" / f)
        (self.root / "tools/bench/rowlib.inc").write_text(ROWLIB)  # rows without the idle checks and the row guard
        (self.root / "tools/prompts.py").write_text("")            # every prompt file is a pinned one
        (self.root / "tools/machine_state.py").write_text("def host_facts(name): return {}\n")
        (self.root / "tools/lossy_repeat.py").write_text("import json, sys; print(json.dumps({'argv': sys.argv}))\n")
        (self.root / "build/eryth").write_text(ENGINE)
        (self.root / "build/eryth").chmod(0o755)
        for n in (2048, 4096, 16384):
            (self.root / f"prompts/ids_{n}.txt").write_text("1 2 3\n")

    def bench(self, *steps, lossy=True, **env):
        r = subprocess.run(["/bin/bash", str(self.root / "tools/bench/fast_lossy.sh"), *steps], capture_output=True, text=True,
                           env={"PATH": os.environ["PATH"], "HOME": str(self.root), "MODEL": "m", "OUT": str(self.root / "out"),
                                "PROMPTS": str(self.root / "prompts"), "GPU_LOCKS": str(self.root / "gpu.lock"), "REPS": "1",
                                "LOSSY": "true" if lossy else "false", **env}, timeout=120)
        return r.returncode, r.stdout + r.stderr

    def test_grid_and_quality_pass_with_lossy_rows(self):
        rc, out = self.bench("refs", "grid", "quality")
        self.assertEqual(rc, 0, out)

    def test_grid_fails_on_a_row_that_is_not_lossy(self):
        rc, out = self.bench("refs", "grid", lossy=False)
        self.assertEqual(rc, 1, out)
        self.assertIn("grid fast-lossy-2048-r1: the row is not lossy", out)

    def test_energy_fails_on_a_row_that_is_not_lossy(self):
        rc, out = self.bench("energy")
        self.assertEqual(rc, 0, out)
        shutil.rmtree(self.root / "out")
        rc, out = self.bench("energy", lossy=False)
        self.assertEqual(rc, 1, out)
        self.assertIn("energy fast-lossy-energy-r1: the row is not lossy", out)

    def test_quality_fails_without_a_lossy_row(self):
        self.assertEqual(self.bench("refs", "grid")[0], 0)
        results = self.root / "out/results.jsonl"
        rows = [json.loads(l) for l in results.read_text().splitlines()]
        for change in (lambda r: {**r, "settings": {"lossy": False}}, lambda r: None):  # not lossy; no row at all
            new = [change(r) if "fast-lossy-2048" in r["tag"] else r for r in rows]
            results.write_text("".join(json.dumps(r) + "\n" for r in new if r))
            rc, out = self.bench("quality")
            self.assertEqual(rc, 1, out)
            self.assertIn("quality fast-lossy 2048: no lossy grid row", out)
            self.assertNotIn("quality fast-lossy 16384: no lossy", out)

    def test_which_configs_must_be_lossy(self):
        for config, want in (("x=--preset,fast-lossy,--fast-accept,2", 0), ("x=--preset,fast-lossy,--fast-accept,0", 0),
                             ("x=QW_DFADAPT=1,--preset,fast-lossy", 1), ("x=QW_FASTACC=1.5,--preset,balanced", 1),
                             ("x=QW_FASTACC=0,--preset,fast-lossy", 0), ("balanced", 0)):
            shutil.rmtree(self.root / "out", ignore_errors=True)
            rc, out = self.bench("refs", "grid", lossy=False, CONFIGS=config, LENGTHS="2048")
            self.assertEqual(rc, want, (config, out))

    def test_repeat_wraps_the_ring(self):
        for lengths, want in (("2048 16384", 16384), ("16384 4096 2048", 4096)):
            shutil.rmtree(self.root / "out", ignore_errors=True)
            rc, out = self.bench("repeat", LENGTHS=lengths, CONFIGS="fast-lossy")
            self.assertEqual(rc, 0, out)
            argv = json.loads((self.root / "out/repeat_fast-lossy.json").read_text())["argv"]
            self.assertEqual(Path(argv[argv.index("--ids") + 1]).name, f"ids_{want}.txt")
        rc, out = self.bench("repeat", LENGTHS="2048")
        self.assertEqual(rc, 1, out)
        self.assertIn("no prompt wraps the DFlash ring", out)

    def repeat(self, **env):
        """`repeat` with the default CONFIGS and the real tools/lossy_repeat.py: exit code, output, each config's result"""
        shutil.copy(ROOT / "tools/lossy_repeat.py", self.root / "tools/lossy_repeat.py")
        (self.root / "build/eryth").write_text(SERVE)
        (self.root / "prompts/ids_16384.txt").write_text(" ".join(str(i * i % 997) for i in range(4000)))
        shutil.rmtree(self.root / "out", ignore_errors=True)
        rc, out = self.bench("repeat", **env)
        return rc, out, {c: json.loads((self.root / f"out/repeat_{c}.json").read_text()) for c in ("balanced", "fast-lossy")}

    def test_repeat_allows_other_draft_counts_only_without_a_margin(self):
        # without a margin the MTP entry of a cached prefix's last token may give other drafts, never other tokens
        rc, out, res = self.repeat(SPLIT_COUNTS="balanced")
        self.assertEqual(rc, 0, out)
        self.assertTrue(res["balanced"]["ok"] and res["fast-lossy"]["ok"], res)
        rc, out, res = self.repeat(SPLIT_COUNTS="fast-lossy")
        self.assertEqual(rc, 1, out)
        self.assertTrue(res["balanced"]["ok"], res)
        self.assertEqual([(len(d["differ"]), d["differ"][0]["ids_same"]) for d in res["fast-lossy"]["split"]], [(144, True)])

    def test_repeat_fails_when_a_split_changes_the_tokens(self):
        for preset, other in (("balanced", "fast-lossy"), ("fast-lossy", "balanced")):
            rc, out, res = self.repeat(SPLIT_IDS=preset)
            self.assertEqual(rc, 1, out)
            self.assertEqual((res[preset]["ok"], res[other]["ok"]), (False, True), res)

    def test_lossy_repeat_refuses_an_engine_that_does_not_say_whether_it_is_lossy(self):
        # with a margin the draft counts must agree too; without the field that comparison would be left out unnoticed
        self.repeat()  # installs the real script and the made-up engine
        cmd = [sys.executable, str(self.root / "tools/lossy_repeat.py"), "--model", "m", "--ids", str(self.root / "prompts/ids_16384.txt"),
               "--preset", "balanced", "--", "--fast-accept", "2"]
        for field in ("serve", "cli", "serve null", "cli 1", 'serve "true"'):
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env={**os.environ, "LOSSY_FIELD": field})
            self.assertEqual(r.returncode, 1, (field, r))
            self.assertIn("settings.lossy", r.stderr, field)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r)


if __name__ == "__main__":
    unittest.main()
