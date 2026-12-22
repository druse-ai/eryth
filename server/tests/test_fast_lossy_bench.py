"""tools/bench/fast_lossy.sh's own checks, on a made-up engine (no GPU, no weights): `grid`, `quality` and `energy` fail when a
config that asks for a relaxed acceptance margin gives a row that is not lossy (it would compare balanced with itself),
and `repeat` runs a prompt that wraps the DFlash drafter's 2,048-slot KV ring."""

import json
import os
import shutil
import subprocess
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


class TestFastLossyBench(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for d in ("tools/bench", "build", "prompts"):
            (self.root / d).mkdir(parents=True)
        for f in ("fast_lossy.sh", "locks.inc"):
            shutil.copy(ROOT / "tools/bench" / f, self.root / "tools/bench" / f)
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


if __name__ == "__main__":
    unittest.main()
