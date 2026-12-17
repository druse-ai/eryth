"""Wheel build hook: build.sh compiles the engine and links the Rust server into it (needs clang++ and cargo); the
binary ships as a wheel script, so pip/uv install it as <env>/bin/eryth with no Python launcher in between."""
import os
import platform
import subprocess
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

MACOS_MIN = "15.0"  # MTLLanguageVersion3_2 (src/engine.mm) needs macOS 15


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if self.target_name != "wheel":
            return
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise RuntimeError("eryth builds only on macOS on Apple Silicon (Metal)")
        root = Path(self.root)
        env = dict(os.environ)
        env.setdefault("MACOSX_DEPLOYMENT_TARGET", MACOS_MIN)
        env["ERYTH_STRIP"] = "1"
        subprocess.run([str(root / "build.sh")], check=True, env=env)
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-macosx_{env['MACOSX_DEPLOYMENT_TARGET'].replace('.', '_')}_arm64"
        build_data["shared_scripts"][str(root / "build" / "eryth")] = "eryth"
