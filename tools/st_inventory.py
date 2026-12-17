#!/usr/bin/env python3
"""Print every tensor in an MLX safetensors snapshot: name, dtype, shape, file (headers only, no data read)."""
import json, struct, sys, glob, os, re
d = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    for k, v in h.items():
        if k == "__metadata__": continue
        rows.append((k, v["dtype"], v["shape"], os.path.basename(f)[6:11]))
pat = sys.argv[2] if len(sys.argv) > 2 else None
for k, dt, sh, f in sorted(rows):
    if pat and not re.search(pat, k): continue
    print(f"{k} {dt} {sh} {f}")
