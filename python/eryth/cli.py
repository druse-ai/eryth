"""The `eryth` command.

    eryth server --model DIR [--port 8104 ...]   OpenAI-compatible HTTP server (docs/server.md)
    eryth serve --model DIR [--ctx auto]         engine JSON-lines protocol on stdin/stdout (docs/protocol.md)
    eryth --model DIR --ids FILE [--gen N]       one-shot generation from token ids

`server` runs the bundled Python server with the bundled engine; every other command goes to the engine binary.
"""
import os
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def engine_path() -> Path:
    p = HERE / "bin" / "eryth"
    if not p.is_file():
        sys.exit(f"eryth: engine binary missing from this install ({p}); reinstall the macOS arm64 wheel")
    if not os.access(p, os.X_OK):
        p.chmod(0o755)
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__.strip())
        return
    if argv[0] in ("-V", "--version"):
        from eryth import __version__
        print(f"eryth {__version__}")
        return
    if argv[0] == "server":
        rest = argv[1:]
        if not any(a == "--engine" or a.startswith("--engine=") for a in rest):
            rest += ["--engine", shlex.quote(str(engine_path()))]  # server shlex-splits --engine
        sys.path.insert(0, str(HERE / "_server"))  # the server modules import each other as top-level modules
        import server
        server.main(rest)
        return
    eng = str(engine_path())
    os.execv(eng, [eng, *argv])
