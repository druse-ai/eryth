#!/usr/bin/env python3
"""Unit tests for the DFlash bench's row tools, on a fake bench directory (no GPU, no model):

  python3 tools/test_glimmer_dflash.py          (stdlib only)

Covers: glimmer_dflash_rows.py leaves a run out of the medians when rowguard marks it with any contended_<rule>
verdict, not only "contended"; it joins each run's decode window with the power log (energy, tokens per joule) and
compares llama.cpp's drafted output with its own plain output; power_log.energy_rows gives null, never zero, when no
reading falls in the window or the log failed; glimmer_dflash_table.py leaves the same runs out.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import power_log  # noqa: E402


def run(row_tps, guard, t0):
    return {"prompt": 1792, "decode_tps": row_tps, "decode_s": 2.0, "tokens_per_round": 3.0, "accept_at": [1, 1, 1, 1],
            "draft_n": 10, "draft_n_accepted": 8, "decode_t0": t0, "decode_t1": t0 + 2.0, "rowguard": guard}


class Rows(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="dflash-test-")
        self.addCleanup(shutil.rmtree, self.d, True)
        b, p = os.path.join(self.d, "b"), os.path.join(self.d, "p")
        os.makedirs(b), os.makedirs(p)
        open(os.path.join(p, "ids_2048.txt"), "w").write("1 2 3")
        json.dump({"machine": "Mac0,0", "chip": "Apple M0", "gpu_cores": 1, "memory_gb": 1, "macos": "0", "macos_build": "0",
                   "eryth_commit": "abc"}, open(os.path.join(b, "manifest.json"), "w"))
        open(os.path.join(b, "drafter_sha256.txt"), "w").write("aa  /x/model.safetensors\nbb  /x/d.gguf\n")
        rows = []
        for i, (rep, mode, tps, guard, text) in enumerate([
                ("r1", "plain", 30.0, {}, "A"), ("r2", "plain", 10.0, {"contended_pid_rule": True}, "A"),
                ("r3", "plain", 32.0, {"contended_pid_rule": False}, "A"),
                ("r1", "dflash", 60.0, {}, "A"), ("r2", "dflash", 61.0, {}, "A"), ("r3", "dflash", 62.0, {}, "A"),
                ("r1", "plain_llama", 29.0, {}, "B"), ("r1", "llamang7", 90.0, {}, "B"), ("r2", "plain_llama", 29.0, {}, "B"),
                ("r2", "llamang7", 91.0, {}, "C"), ("r3", "plain_llama", 29.0, {}, "B"), ("r3", "llamang7", 92.0, {}, "B")]):
            r = run(tps, guard, 1000.0 + 10 * i)
            r["tag"] = f"ids_2048 {rep} {mode}"
            rows.append(r)
            open(os.path.join(b, f"ids_2048_{rep}_{mode}.txt"), "w").write(text)
        with open(os.path.join(b, "rows.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        with open(os.path.join(b, "power_1.jsonl"), "w") as f:   # 50 W throughout, except the first run's window
            f.writelines(json.dumps({"t": 990.0 + 0.25 * k, "power_w": 100.0 if 1000 <= 990.0 + 0.25 * k <= 1003 else 50.0})
                         + "\n" for k in range(600))
        self.out = os.path.join(self.d, "out.jsonl")
        self.txt = subprocess.run([sys.executable, os.path.join(HERE, "glimmer_dflash_rows.py"), b, p, self.out],
                                  capture_output=True, text=True, check=True).stdout
        self.rows = [json.loads(l) for l in open(self.out)]

    def test_contended_rule_left_out(self):
        self.assertIn("plain 31.0 [30.0-32.0]", self.txt)
        self.assertIn("contended=1", self.txt)
        tab = subprocess.run([sys.executable, os.path.join(HERE, "glimmer_dflash_table.py"), self.out],
                             capture_output=True, text=True, check=True).stdout
        self.assertIn("| 31.0 [30.0-32.0] |", tab)
        self.assertIn("contended (left out): 1", tab)

    def test_energy_and_own_plain(self):
        first = self.rows[0]["energy"]
        self.assertAlmostEqual(first["mean_w"], 100.0)
        self.assertAlmostEqual(first["energy_j"], 200.0)
        self.assertAlmostEqual(first["tokens_per_j"], 60.0 / 200.0, places=4)
        ng = [o for o in self.rows if o["mode"] == "llamang7"]
        self.assertEqual([o["identical_to_own_plain"] for o in ng], [True, False, True])
        self.assertEqual([o["identical_to_plain"] for o in ng], [False, False, False])
        self.assertIsNone(next(o for o in self.rows if o["mode"] == "plain_llama")["drafter"])


class Energy(unittest.TestCase):
    def test_no_reading_is_null(self):
        self.assertIsNone(power_log.energy_rows([{"t": 5.0, "power_w": 40.0}], 100.0, 101.0)["energy_j"])
        self.assertIsNone(power_log.energy_rows([{"t": 100.5, "power_w": None}], 100.0, 101.0)["energy_j"])

    def test_failed_log_is_null(self):
        self.assertIsNone(power_log.energy_rows([{"error": "no PSTR"}, {"t": 100.5, "power_w": 40.0}], 100.0, 101.0)["energy_j"])


if __name__ == "__main__":
    unittest.main()
