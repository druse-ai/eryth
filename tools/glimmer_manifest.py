#!/usr/bin/env python3
"""Host manifest for a Muse Glimmer result: glimmer_manifest.py MODEL_DIR IDS_FILE ERYTH_COMMIT

Prints one JSON object: machine, chip, GPU cores, memory, macOS version and build, the eryth commit, the SHA-256 of
the prompt ids file and of every safetensors shard the model's index names.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys


def sh(*c):
    return subprocess.run(c, capture_output=True, text=True, timeout=60).stdout.strip()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def gpu_cores():
    for line in sh("system_profiler", "SPDisplaysDataType").splitlines():
        if "Total Number of Cores" in line:
            return int(line.split(":")[1])
    sys.exit("system_profiler gave no GPU core count")


def main():
    m, ids, commit = sys.argv[1:4]
    shards = sorted(set(json.load(open(os.path.join(m, "model.safetensors.index.json")))["weight_map"].values()))
    print(json.dumps({"machine": sh("sysctl", "-n", "hw.model"), "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"),
                      "gpu_cores": gpu_cores(), "memory_gb": int(sh("sysctl", "-n", "hw.memsize")) // 2**30,
                      "macos": platform.mac_ver()[0], "macos_build": sh("sw_vers", "-buildVersion"),
                      "eryth_commit": commit, "ids_sha256": sha(ids), "model": os.path.basename(m.rstrip("/")),
                      "model_sha256": {s: sha(os.path.join(m, s)) for s in shards}}))


if __name__ == "__main__":
    main()
