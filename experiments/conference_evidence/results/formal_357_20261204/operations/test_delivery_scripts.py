"""Evidence integrity tests for the cloud packaging and local verifier."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from download_formal import verify_delivery
from finalize_formal import build_delivery, shard_entries, sha256


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


class DeliveryTests(unittest.TestCase):
    def test_shard_split_and_raw_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            for i in range(9):
                path = root / f"raw_{i}.bin"
                path.write_bytes(bytes((j * 17 + i) % 256 for j in range(600)))
                entries.append((f"formal/results/full/C{i}/raw.bin", path))
            artifacts = shard_entries(root, "test", entries, max_bytes=2100)
            self.assertGreater(len(artifacts), 1)
            self.assertTrue(all(a["bytes"] <= 2100 for a in artifacts))
            self.assertEqual(sum(a["files"] for a in artifacts), len(entries))

    def test_full_delivery_preserves_scientific_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ops, incoming, formal = root / "ops", root / "incoming", root / "ops/formal"
            formal.mkdir(parents=True)
            incoming.mkdir()
            cases = [{"case_id": f"A_{i:03d}", "group": "A",
                      "scenario_id": f"scenario_{i // 17:02d}"} for i in range(357)]
            plan = {"kind": "full", "cases": cases}
            write_json(incoming / "conference_full_plan.json", plan)
            (incoming / "conference_source.tar.gz").write_bytes(b"frozen source")
            source = {"commit": "a" * 40, "tree": "b" * 40,
                      "archive_sha256": sha256(incoming / "conference_source.tar.gz"),
                      "archive_bytes": len(b"frozen source")}
            write_json(incoming / "source_manifest.json", source)
            write_json(incoming / "formal_manifest.json", {
                "source_commit": source["commit"],
                "full_plan_sha256": sha256(incoming / "conference_full_plan.json"),
                "source_manifest_sha256": sha256(incoming / "source_manifest.json"),
                "source_archive_sha256": source["archive_sha256"]})
            write_json(formal / "latest_driver_summary.json", {
                "source_commit": source["commit"], "plan_cases": 357, "status": "COMPLETE"})
            write_json(formal / "analysis/CLOUD_EVIDENCE.json", {
                "expected_cases": 357, "recorded_cases": 357,
                "all_case_identity_verified": True,
                "plan_sha256": sha256(incoming / "conference_full_plan.json")})
            for i, case in enumerate(cases):
                folder = formal / "results/full" / case["case_id"]
                write_json(folder / "summary.json", {
                    "case_id": case["case_id"], "stop": "SUCCESS" if i else "PHYSICAL_LIMIT"})
                write_json(folder / "identity.json", {"case": case})
                (folder / "steps.jsonl").write_text("{\"t\":0}\n", encoding="utf-8")
                write_json(folder / "run/proofs/000.json", {"certified": i % 2 == 0})
            out = root / "delivery"
            result = build_delivery(ops, incoming, out)
            self.assertEqual(result["status"], "COMPLETE")
            self.assertEqual(result["summaries"], 357)
            self.assertEqual(result["scientific_stops"]["PHYSICAL_LIMIT"], 1)
            verified = verify_delivery(out)
            self.assertEqual(verified["files_verified"], result["file_count"])
            with self.assertRaises(FileExistsError):
                build_delivery(ops, incoming, out)
            artifact = out / result["artifacts"][0]["path"]
            with artifact.open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaises(ValueError):
                verify_delivery(out)


if __name__ == "__main__":
    unittest.main()
