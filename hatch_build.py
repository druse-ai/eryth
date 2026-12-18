"""Wheel build hook: build.sh compiles the engine and links the Rust server into it (needs clang++ and cargo); the
binary ships as a wheel script, so pip/uv install it as <env>/bin/eryth with no Python launcher in between."""
import os
import platform
import subprocess
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

MACOS_MIN = "15.0"  # MTLLanguageVersion3_2 (src/engine_load.mm) needs macOS 15


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if self.target_name != "wheel":
            return
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise RuntimeError("eryth builds only on macOS on Apple Silicon (Metal)")
        root = Path(self.root)
        env = dict(os.environ)
        if env.get("ERYTH_NO_SERVER", "") not in ("", "0"):
            # an inherited ERYTH_NO_SERVER=1 would build a wheel whose `eryth server` does not exist
            raise RuntimeError("ERYTH_NO_SERVER is set: the wheel must include the server; unset it to build one")
        env.setdefault("MACOSX_DEPLOYMENT_TARGET", MACOS_MIN)
        target = env["MACOSX_DEPLOYMENT_TARGET"]
        major, minor = (target.split(".") + ["0"])[:2]
        if (int(major), int(minor)) < tuple(int(x) for x in MACOS_MIN.split(".")):
            raise RuntimeError(f"MACOSX_DEPLOYMENT_TARGET={target} is below {MACOS_MIN}, which eryth needs")
        env["ERYTH_STRIP"] = "1"
        subprocess.run([str(root / "build.sh")], check=True, env=env)  # build.sh passes it to clang++ and checks it too
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-macosx_{major}_{minor}_arm64"
        build_data["shared_scripts"][str(root / "build" / "eryth")] = "eryth"
