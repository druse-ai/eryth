#!/usr/bin/env python3
"""One exactness row (JSON line) from a tools/glimmer_check.sh output dir: glimmer_exact_row.py OUT_DIR LENGTH [MODE]

Joins OUT_DIR/manifest.json (host, eryth commit, prompt and model hashes), tf.json (teacher-forced agreement) and
layers.json (per-layer relative L2) into the row docs/bench/glimmer-exactness-<machine>.jsonl holds. LENGTH is the
prompt set's nominal length (2048, 8192, ...); MODE describes how eryth ran (default: plain greedy, W4A16, bf16 KV).
A drafted check (DRAFT_ARGS) has no layers.json: its row has no "layers".
"""
import json
import os
import sys


def main():
    d, length = sys.argv[1], int(sys.argv[2])
    mode = sys.argv[3] if len(sys.argv) > 3 else "greedy, plain (no drafting), W4A16, bf16 KV"
    man = json.load(open(os.path.join(d, "manifest.json")))
    tf = json.load(open(os.path.join(d, "tf.json")))
    lp = os.path.join(d, "layers.json")
    lay = json.load(open(lp)) if os.path.exists(lp) else None
    host = {k: man[k] for k in ("machine", "chip", "gpu_cores", "memory_gb", "macos", "macos_build")}
    ref = tf.pop("reference", None) or (lay or {}).get("reference")
    tf.pop("seconds", None)
    row = {"kind": "glimmer-exactness", "prompt_set": "eryth-prompts-v1 (Glimmer tokenizer)", "length": length,
           "host": host, "eryth_commit": man["eryth_commit"], "ids_sha256": man["ids_sha256"], "model": man["model"],
           "model_sha256": man["model_sha256"], "eryth_mode": mode, "reference": ref, "teacher_forced": tf}
    if lay:
        row["layers"] = lay["layers"]
    print(json.dumps(row))


if __name__ == "__main__":
    main()
