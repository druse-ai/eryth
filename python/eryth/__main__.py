"""`python -m eryth ...`: run the native `eryth` binary this wheel installed into the environment's scripts dir."""
import os
import sys
import sysconfig
from pathlib import Path


def find_eryth() -> str:
    for scheme in (sysconfig.get_default_scheme(), f"{os.name}_user"):
        try:
            p = Path(sysconfig.get_path("scripts", scheme)) / "eryth"
        except KeyError:
            continue
        if p.is_file():
            return str(p)
    sys.exit("eryth: the eryth binary is missing from this environment; reinstall the macOS arm64 wheel")


if __name__ == "__main__":
    exe = find_eryth()
    os.execv(exe, [exe, *sys.argv[1:]])
