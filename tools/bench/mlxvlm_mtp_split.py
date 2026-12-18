#!/usr/bin/env python3
"""Make mlx-vlm's own Qwen4 MTP drafter for mlxspec.py --kind mtp, the way mlx-vlm's README documents ("Use
`mlx_vlm.convert --mtp` to extract a native head alongside a converted target"): the same call convert.py makes for
--mtp -q (detect_mtp_splitter(src).split(src, out, q_bits=4, q_group_size=64)), run on the MTP-bearing part of the
original Qwen/Qwen4-35B-A3B checkpoint. The base conversion is skipped because the target is mlx-community 4-bit.

  mlxvlm_mtp_split.py SRC OUT      (python with mlx-vlm; a short GPU job, so run it under the GPU lock)

SRC: a directory with the original checkpoint's config.json and the safetensors shards that hold the mtp.* tensors
(2026-12-17: Qwen/Qwen4-35B-A3B c93e56b, shards 31-33), plus a SOURCE.txt saying where they came from.
OUT gets model.safetensors, config.json and MADE_BY.json (how it was made, the mlx-vlm version, the SHA-256 of
model.safetensors); mlxspec.py copies MADE_BY.json into each row. Point mlxspec.py at OUT with MLXSPEC_MTPDIR=OUT or a
file mlxspec.mtpdir holding the path.
"""
import hashlib
import json
import os
import pathlib
import shutil
import sys
import time

import mlx_vlm
from mlx_vlm.speculative.drafters.mtp_split import detect_mtp_splitter


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: mlxvlm_mtp_split.py SRC OUT")
    src, out = sys.argv[1], sys.argv[2].rstrip("/")
    t = time.time()
    sp = detect_mtp_splitter(pathlib.Path(src))
    assert sp is not None, "no MTP splitter / tensors found"
    sp.split(src, out + ".partial", q_bits=4, q_group_size=64)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(out + ".partial", out)
    h = hashlib.sha256(open(os.path.join(out, "model.safetensors"), "rb").read()).hexdigest()
    srcnote = os.path.join(src, "SOURCE.txt")
    json.dump({"how": "mlx_vlm convert --mtp drafter step: detect_mtp_splitter(src).split(src, out, q_bits=4, "
                      "q_group_size=64)",
               "splitter": type(sp).__name__, "mlx_vlm": mlx_vlm.__version__,
               "source": open(srcnote).read() if os.path.exists(srcnote) else None,
               "model_safetensors_sha256": h, "seconds": round(time.time() - t, 1)},
              open(os.path.join(out, "MADE_BY.json"), "w"), indent=1)
    print("drafter", out, h)


if __name__ == "__main__":
    main()
