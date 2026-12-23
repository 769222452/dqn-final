"""Synthetic records only. These tests never import the simulator or train a policy."""
from copy import deepcopy
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from . import report, space


def fixture(accepted=False):
    state = space.initialize()
    cells = state["cells"]
    k = sorted(cells)[0]
    cells[k].update(witnesses=2, student_hits=19, student_n=20, teacher_hits=1, teacher_n=3,
                    status="MASTERED")
    state.update(refreshed=True, policy_hash="new" if accepted else "bc")
    comparison = dict(n=8, hits=4, failed=0, physical=0, mean_G=.4)
    first = dict(generation=0, stage="BC", flights=10, seconds=1.25, accepted=True,
                 model="bc", candidate="bc", candidate_metrics=comparison, parent_metrics=None,
                 reasons=[], mastered=[], witnessed=[k])
    last = dict(first, generation=13, stage="ARS", model=state["policy_hash"], candidate="new",
                parent_metrics=comparison, accepted=accepted, reasons=[] if accepted else ["NO_RETURN_GAIN"],
                refresh_flights=20, refreshed_mastered=[k], stop_reason="LIMIT")
    rows = []
    for j, draw in enumerate(space.independent()):
        seed = report.BASE_SEED + j
        key = f"ad17_final_{seed}_0"
        target = dict(name=key, range_km=draw["range_km"], speed_mps=draw["speed_mps"])
        case = dict(case_id=key, scenario_id=f"L2_{seed}", target_id=key, target=target,
                    split="final", scenario=dict(seed=seed, level="L2"))
        for m in report.METHODS:
            if m == "ars" and not accepted:
                continue
            failure = m == "teacher" and j == 0
            hit = (j % 2 == 0) and not failure
            category = "CERTIFICATION_REJECTED" if failure else "COMPLETED_HIT" if hit else "COMPLETED_MISS"
            row = dict(seed=seed, level="L2", case_id=key, scenario_id=case["scenario_id"],
                       target_range_km=target["range_km"], target_speed_mps=target["speed_mps"],
                       t_end=3 if failure else 1200, dD_km=-1100 if failure else 0 if hit else 20, dV_mps=0,
                       hit=hit, failed=failure, G=-4 if failure else 1 if hit else -1,
                       physical_violation=False, failure_category=category,
                       evidence_stats=dict(nominal_audit_rejections=int(failure)))
            rows.append(dict(method=m, case=case, row=row, cell=draw["cell"]))
    return [first, last], state, rows, len(rows)+40


class ReportTests(unittest.TestCase):
    def test_end_to_end_resume(self):
        history, state, rows, total = fixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root/"report"
            for h in history:
                h["map_sha256"] = report.snapshot(root, h["generation"], state)
            def run():
                return report.write(root, "fixture", history, state, rows, total)
            manifest = run()
            self.assertEqual(manifest, json.loads((dest/"manifest.json").read_bytes()))
            self.assertEqual(manifest["method"], "dagger")
            self.assertEqual(manifest["cells"]["mastered"], 1)
            self.assertNotIn("ars", manifest["methods"])
            for name, digest in manifest["files"].items():
                self.assertEqual(sha256((dest/name).read_bytes()).hexdigest(), digest)
                if name.endswith(".svg"):
                    ElementTree.parse(dest/name)
            with (dest/"results.csv").open(encoding="utf8") as f:
                table = {(a["subset"], a["method"]): a for a in csv.DictReader(f)}
            self.assertEqual(table["mastered", "teacher"]["n"], "4")
            self.assertEqual(table["mastered", "teacher"]["certification_rejected"], "1")
            self.assertEqual(table["mastered", "teacher"]["completed"], "3")
            self.assertAlmostEqual(float(table["mastered", "teacher"]["mae_range_km"]), 40/3)
            self.assertEqual(table["grid", "dagger"]["hit_rate"], "0.5")
            with (dest/"paired.csv").open(encoding="utf8") as f:
                pair = next(csv.DictReader(f))
            self.assertEqual(pair["gained"], "1")
            self.assertEqual(pair["lost"], "0")
            rows.reverse()
            self.assertEqual(manifest, run())
            (dest/"results.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "report changed"):
                run()
            self.assertEqual((dest/"results.csv").read_bytes(), b"changed")

    def test_no_mastered_and_accepted_ars(self):
        history, state, rows, total = fixture(True)
        history[-1]["refreshed_mastered"] = []
        first = state["cells"][sorted(state["cells"])[0]]
        first.update(status="LEARNABLE", student_hits=7)
        with TemporaryDirectory() as tmp:
            for h in history:
                report.snapshot(tmp, h["generation"], state)
            result = report.write(tmp, "fixture", history, state, rows, total)
            self.assertEqual(result["method"], "ars")
            self.assertEqual(result["cells"]["mastered"], 0)
            with (Path(tmp)/"report/results.csv").open(encoding="utf8") as f:
                empty = next(a for a in csv.DictReader(f) if a["subset"] == "mastered")
            self.assertEqual((empty["n"], empty["hit_rate"], empty["low95"]), ("0", "", ""))

    def test_missing_duplicate_or_unpaired(self):
        history, state, rows, total = fixture()
        methods = list(report.METHODS)[:-1]
        for bad in (rows[:-1], rows+[rows[0]]):
            with self.assertRaises(ValueError):
                report._panel(state["cells"], bad, methods)
        changed = deepcopy(rows[0])
        changed["case"]["scenario"]["field"] = "different"
        with self.assertRaisesRegex(ValueError, "panel drift"):
            report._panel(state["cells"], [changed]+rows[1:], methods)
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "flight total"):
                report.write(tmp, "fixture", history, state, rows, total-1)
            self.assertFalse((Path(tmp)/"report/manifest.json").exists())

    def test_small_denominator(self):
        self.assertIsNone(report._metrics([])["hit_rate"])
        self.assertLess(space.wilson(4, 4)[0], .6)
        self.assertGreater(space.wilson(0, 4)[1], .4)
        self.assertGreater(report._bound(0, 8, -1, 1)[1], 0)


if __name__ == "__main__":
    unittest.main()
