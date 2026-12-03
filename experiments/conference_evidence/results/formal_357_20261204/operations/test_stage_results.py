"""Unit checks for staging safeguards; does not stage the live evidence."""
from pathlib import Path
import tempfile
import unittest

import stage_results as s


class StageResultsTest(unittest.TestCase):
    def test_safe_archive_paths(self):
        self.assertTrue(s.safe_artifact("shards/raw_h3_00_001.zip"))
        for name in ("../raw.zip", "shards/../raw.zip", "shards//raw.zip",
                     "shards/./raw.zip", "shards\\raw.zip", "/shards/raw.zip",
                     "shards/raw.txt", "other/raw.zip"):
            with self.subTest(name=name):
                self.assertFalse(s.safe_artifact(name))

    def test_copy_hash_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            source = base / "source.bin"
            source.write_bytes(b"actual evidence")
            target = base / "staging" / "source.bin"
            row = s.checked_copy(source, target, s.sha256(source), source.stat().st_size)
            self.assertEqual(row["sha256"], s.sha256(source))
            self.assertEqual(target.read_bytes(), source.read_bytes())
            with self.assertRaises(FileExistsError):
                s.checked_copy(source, target)
            with self.assertRaises(ValueError):
                s.checked_copy(source, base / "wrong.bin", "0" * 64)

    def test_readme_uses_report_values(self):
        contrasts = []
        for name in ("B-A", "C-B", "D-C", "D-E"):
            for end in (300, 1200):
                contrasts.append({"contrast": name, "start_s": 0, "end_s": end,
                                  "complete_case_coverage": True,
                                  "available_pair_mean_km": 1.2345 if end == 1200 else 0.1234,
                                  "scenario_bootstrap_ci95_km": [0.1, 2.3]})
        body = s.readme({"contrast_summary": contrasts},
                        {"artifact_count": 191, "file_count": 158664})
        self.assertIn("+1.234", body)
        self.assertIn("191 片", body)
        self.assertIn("158664 个", body)
        self.assertIn("不是单独 300 s 任务", body)
        contrasts.pop()
        with self.assertRaises(ValueError):
            s.readme({"contrast_summary": contrasts},
                     {"artifact_count": 191, "file_count": 158664})

    def test_reject_embedded_credential_without_echoing_it(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "script.txt"
            credential = "github" + "_pat_example"
            path.write_text("credential: " + credential, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Possible credential") as caught:
                s.assert_no_literal_secret(path)
            self.assertNotIn(credential, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
