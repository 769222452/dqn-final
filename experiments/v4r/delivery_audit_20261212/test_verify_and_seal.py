"""Temporary-fixture checks; never opens the live USB experiment."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from .verify_and_seal import seal, sha256, verify_delivery
else:
    from verify_and_seal import seal, sha256, verify_delivery


EXPERIMENT = "fixture-experiment"


def write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def fixture(root: Path) -> tuple[Path, Path, Path, Path]:
    p1, p2, transition, delivery = (root / name for name in
                                     ("p1", "p2", "transition", "delivery"))
    write(p1 / "manifest.json", "{}\n")
    write(p1 / "cases/case1/parent.json", "{}\n")
    write(p1 / "cases/case1/parent_steps.jsonl.gz", "mock gzip bytes")
    write(p1 / "replay_audits/case1_48.json", '{"status":"VALID"}\n')
    write(p1 / "summary_fixture.json", json.dumps({"stage": "EXPANDED_PAIRS_RECORDED",
           "experiment_id": EXPERIMENT, "selected_cases": 24, "parent_cases": 24}) + "\n")
    write(p1 / "operations.jsonl", '{"stage":"RECOVERY_START"}\n{"stage":"COMPLETE"}\n')
    write(p1 / "postprocess.jsonl", '{"stage":"WATCHING"}\n{"stage":"COMPLETE"}\n')
    write(p1 / "orchestrate_stages.py", "# operational launcher\n")
    write(p1 / "orchestrator_stdout.log", "completed\n")
    names = ("manifest.json", "cases/case1/parent.json",
             "cases/case1/parent_steps.jsonl.gz", "replay_audits/case1_48.json",
             "summary_fixture.json")
    rows = [{"path": name, "bytes": (p1 / name).stat().st_size,
             "sha256": sha256(p1 / name)} for name in names]
    write(p1 / "evidence_manifest.json", json.dumps({
        "schema": "v4r-recovery-expanded-evidence/1", "experiment_id": EXPERIMENT,
        "files": rows, "file_count": len(rows),
        "total_bytes": sum(row["bytes"] for row in rows)}) + "\n")
    write(p2 / "rank_analysis.json", json.dumps({
        "status": "COMPLETE", "experiment_id": EXPERIMENT,
        "input_manifest_sha256": sha256(p1 / "manifest.json"),
        "input_file_sha256": {"cases/case1/parent.json": sha256(p1 / "cases/case1/parent.json")}}) + "\n")
    write(p2 / "RANK_AUDIT_ZH.md", "# fixture\n")
    write(p2 / "screened_candidates.csv", "rank,status\n")
    write(transition / "audit.json", '{"status":"VALID"}\n')
    return p1, p2, transition, delivery


class DeliveryTests(unittest.TestCase):
    def test_complete_fixture_seals_all_three_trees_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            p1, p2, transition, delivery = fixture(Path(directory))
            body = seal(p1, p2, transition, delivery, EXPERIMENT)
            self.assertIn(("p1", "operations.jsonl"),
                          {(row["root"], row["path"]) for row in body["files"]})
            self.assertIn(("p2", "rank_analysis.json"),
                          {(row["root"], row["path"]) for row in body["files"]})
            self.assertIn(("transition", "audit.json"),
                          {(row["root"], row["path"]) for row in body["files"]})
            self.assertEqual(body, seal(p1, p2, transition, delivery, EXPERIMENT))
            self.assertEqual(body, verify_delivery(delivery / "DELIVERY_MANIFEST.json",
                             {"p1": p1, "p2": p2, "transition": transition}, EXPERIMENT))

    def test_refuses_incomplete_postprocessing(self):
        with tempfile.TemporaryDirectory() as directory:
            p1, p2, transition, delivery = fixture(Path(directory))
            write(p1 / "postprocess.jsonl", '{"stage":"WATCHING"}\n')
            with self.assertRaisesRegex(ValueError, "postprocessing is not complete"):
                seal(p1, p2, transition, delivery, EXPERIMENT)
            self.assertFalse(delivery.exists())

    def test_refuses_changed_p1_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            p1, p2, transition, delivery = fixture(Path(directory))
            write(p1 / "cases/case1/parent_steps.jsonl.gz", "changed")
            with self.assertRaisesRegex(ValueError, "P1 evidence hash/size mismatch"):
                seal(p1, p2, transition, delivery, EXPERIMENT)

    def test_refuses_changed_p2_input(self):
        with tempfile.TemporaryDirectory() as directory:
            p1, p2, transition, delivery = fixture(Path(directory))
            write(p2 / "rank_analysis.json", json.dumps({
                "status": "COMPLETE", "experiment_id": EXPERIMENT,
                "input_manifest_sha256": "wrong", "input_file_sha256": {"manifest.json": "wrong"}}))
            with self.assertRaisesRegex(ValueError, "P2 analysis was not made"):
                seal(p1, p2, transition, delivery, EXPERIMENT)

    def test_refuses_changed_file_after_sealing(self):
        with tempfile.TemporaryDirectory() as directory:
            p1, p2, transition, delivery = fixture(Path(directory))
            seal(p1, p2, transition, delivery, EXPERIMENT)
            write(p2 / "screened_candidates.csv", "changed\n")
            with self.assertRaisesRegex(ValueError, "hash/size mismatch"):
                verify_delivery(delivery / "DELIVERY_MANIFEST.json",
                                {"p1": p1, "p2": p2, "transition": transition}, EXPERIMENT)


if __name__ == "__main__":
    unittest.main()
