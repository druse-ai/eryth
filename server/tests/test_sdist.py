"""The sdist holds every file the build reads. The PyPI wheel is built from the unpacked sdist, not from the checkout,
so a file that pyproject.toml's sdist `include` leaves out breaks only the release build."""
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
UNUSED = {"server-rs/rustfmt.toml"}  # read by `cargo fmt` only
SKIP = {"target", "__pycache__"}  # build output


class Sdist(unittest.TestCase):
    def test_has_every_source_file(self):
        cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
        include = cfg["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
        for p in include:
            self.assertTrue(p.startswith("/") and (ROOT / p[1:]).exists(), f"sdist include: no {p}")
            self.assertEqual((ROOT / p[1:]).is_dir(), p.endswith("/"), p)
        found = [ROOT / "build.sh", ROOT / "hatch_build.py"]
        for d in ("src", "server-rs", "python"):
            found += [p for p in (ROOT / d).rglob("*") if p.is_file()]
        files = {str(p.relative_to(ROOT)) for p in found if not SKIP & set(p.parts) and p.name[0] != "."} - UNUSED
        self.assertIn("server-rs/src/lib.rs", files)
        missing = [f for f in sorted(files)
                   if not any("/" + f == p or (p.endswith("/") and ("/" + f).startswith(p)) for p in include)]
        self.assertEqual(missing, [], "not in pyproject.toml's sdist include")


if __name__ == "__main__":
    unittest.main()
