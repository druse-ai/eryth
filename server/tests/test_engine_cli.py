"""The engine binary's own checks that need no model and no GPU work: files it writes, files it parses, options."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from backend import BIN


def run(*args, env=None, timeout=60):
    return subprocess.run([BIN, *map(str, args)], capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, **(env or {})})


class TestDump(unittest.TestCase):
    """serve's `logits` dump: only a plain file name inside --dump-dir."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dir = self.root / "dumps"
        self.dir.mkdir()
        self.addCleanup(self.tmp.cleanup)

    def dump(self, name):
        return run("selftest-dump", self.dir, name)

    def test_writes_inside_the_directory(self):
        (self.dir / "a.bin").write_text("a longer old content")
        self.assertEqual(self.dump("a.bin").returncode, 0)
        self.assertEqual((self.dir / "a.bin").read_text(), "eryth")

    def test_paths_are_refused(self):
        victim = self.root / "victim"
        victim.write_text("keep")
        for name in ("../victim", str(victim), "sub/x", "..", ".", "", "x" * 300):
            self.assertEqual(self.dump(name).returncode, 1, name)
        self.assertEqual(victim.read_text(), "keep")

    def test_links_and_special_files_are_refused(self):
        victim = self.root / "victim"
        victim.write_text("keep")
        (self.dir / "sym").symlink_to(victim)
        os.link(victim, self.dir / "hard")
        os.mkfifo(self.dir / "fifo")
        (self.dir / "d").mkdir()
        for name in ("sym", "hard", "fifo", "d"):
            self.assertEqual(self.dump(name).returncode, 1, name)
        self.assertEqual(victim.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
