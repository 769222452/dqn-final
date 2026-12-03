"""Local checks for no-retry resume classification (no flight execution)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from formal_driver import inspect_case


class ResumeStateTests(unittest.TestCase):
    def test_pending_complete_blocked_and_mismatch(self):
        case = {"case_id": "A_s00", "group": "A"}
        source = {"commit": "a" * 40, "file_sha256": {"f": "b" * 64}}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            output, blocked = root / "results", root / "blocked"
            blocked.mkdir()
            self.assertEqual(inspect_case(output, case, source, blocked), "pending")
            path = output / "full" / case["case_id"]
            path.mkdir(parents=True)
            self.assertEqual(inspect_case(output, case, source, blocked), "blocked")
            (path / "summary.json").write_text(json.dumps({"case_id": "A_s00", "group": "A",
                                                             "completed": False, "stop": "PHYSICAL_LIMIT"}))
            (path / "identity.json").write_text(json.dumps({"source_commit": "a" * 40,
                                                              "case": case, "file_sha256": {"f": "b" * 64}}))
            self.assertEqual(inspect_case(output, case, source, blocked), "completed")
            identity = json.loads((path / "identity.json").read_text())
            identity["source_commit"] = "c" * 40
            (path / "identity.json").write_text(json.dumps(identity))
            with self.assertRaisesRegex(ValueError, "identity differs"):
                inspect_case(output, case, source, blocked)
            (blocked / "A_s00.json").write_text("{}")
            self.assertEqual(inspect_case(output, case, source, blocked), "blocked")


if __name__ == "__main__":
    unittest.main()
