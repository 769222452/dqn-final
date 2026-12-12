"""Tests use only temporary fake postprocess and verifier files."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

if __package__:
    from .wait_and_seal import postprocess_state, watch
else:
    from wait_and_seal import postprocess_state, watch


def write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def records(*stages: str) -> str:
    return "".join(json.dumps({"stage": stage}) + "\n" for stage in stages)


class WaitAndSealTests(unittest.TestCase):
    def test_runs_verifier_once_after_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p1, delivery, verifier = root / "p1", root / "delivery", root / "fake.py"
            write(p1 / "postprocess.jsonl", records("WATCHING"))
            write(verifier, "from pathlib import Path\np=Path('count.txt')\np.write_text(str(int(p.read_text())+1 if p.exists() else 1))\n")

            def complete_later():
                time.sleep(0.03)
                write(p1 / "postprocess.jsonl", records("WATCHING", "COMPLETE"))

            thread = threading.Thread(target=complete_later)
            thread.start()
            self.assertEqual("SEALED", watch(p1, delivery, Path(sys.executable), verifier, 0.01))
            thread.join()
            self.assertEqual("1", (root / "count.txt").read_text(encoding="utf-8"))
            stages = [json.loads(line)["stage"] for line in
                      (delivery / "seal_status.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(["WATCHING", "STARTED", "SEALED"], stages)
            with self.assertRaises(FileExistsError):
                watch(p1, delivery, Path(sys.executable), verifier, 0.01)
            self.assertEqual("1", (root / "count.txt").read_text(encoding="utf-8"))

    def test_stops_if_postprocess_halted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p1, delivery, verifier = root / "p1", root / "delivery", root / "fake.py"
            write(p1 / "postprocess.jsonl", records("WATCHING", "HALTED"))
            write(verifier, "raise AssertionError('must not run')\n")
            self.assertEqual("HALTED", watch(p1, delivery, Path(sys.executable), verifier, 0.01))
            rows = [json.loads(line) for line in
                    (delivery / "seal_status.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual("postprocess_halted", rows[-1]["reason"])

    def test_verifier_failure_is_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p1, delivery, verifier = root / "p1", root / "delivery", root / "fake.py"
            write(p1 / "postprocess.jsonl", records("WATCHING", "COMPLETE"))
            write(verifier, "from pathlib import Path\np=Path('count.txt')\np.write_text(str(int(p.read_text())+1 if p.exists() else 1))\nraise RuntimeError('fixture failure')\n")
            self.assertEqual("HALTED", watch(p1, delivery, Path(sys.executable), verifier, 0.01))
            self.assertEqual("1", (root / "count.txt").read_text(encoding="utf-8"))
            with self.assertRaises(FileExistsError):
                watch(p1, delivery, Path(sys.executable), verifier, 0.01)
            self.assertEqual("1", (root / "count.txt").read_text(encoding="utf-8"))

    def test_incomplete_final_log_line_is_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "postprocess.jsonl"
            write(path, records("WATCHING") + '{"stage":"COMP')
            self.assertEqual("WAITING", postprocess_state(path))


if __name__ == "__main__":
    unittest.main()
