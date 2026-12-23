"""Synthetic full-schema records. No dynamics, training, or test-set evaluation."""
from copy import deepcopy
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from . import report, space
from .contract import save, digest
from .test_evidence import fixture_panel


def fixture(root, accepted=False, mastered=True):
    root = Path(root)
    rows, panel, frozen = fixture_panel(accepted)
    student = frozen["models"]["bc"]
    state = space.initialize()
    k = sorted(state["cells"])[0]
    state["cells"][k].update(witnesses=2, student_hits=19 if mastered else 7, student_n=20,
                             teacher_hits=1, teacher_n=3, status="MASTERED" if mastered else "LEARNABLE")
    for cell in state["cells"].values():
        cell.update(observation="NEVER_OBSERVED", mastery_event="NONE")
    state["cells"][k].update(observation="MASTERED" if mastered else "BELOW_THRESHOLD")
    state.update(refreshed=True, policy_hash=frozen["applied"])
    comparison = dict(n=8, hits=4, failed=0, physical=0, mean_G=.4)
    admission = dict(coverage_status="FULL_QUOTA", protected_counts={k: 10}, insufficient_cells=[],
                     group_counts=dict(core=10))
    history = []
    for g, stage in [(0, "BC"), (1, "DAgger"), (13, "ARS")]:
        parent = student if g else None
        candidate = "a"*64 if g == 13 else "d"*64 if g else student
        model = frozen["applied"] if g == 13 else student
        obs = dict(generation=g, selected=model, policy_hash=parent, stagnant=0, stop=g==1,
                   first_mastered=[], reacquired_mastered=[], lost_mastered=[], never_observed=[],
                   not_retested=[], insufficient=[]) if g != 13 else None
        actor = parent if obs else None
        plot = (report.snapshot(root, g, dict(state, policy_hash=actor)) if obs else history[-1]["map_sha256"])
        h = dict(generation=g, stage=stage, flights=10, seconds=1.25, accepted=g == 0 or (g == 13 and accepted),
                 model=model, candidate=candidate, candidate_metrics=comparison, parent_metrics=comparison if g else None,
                 reasons=[], mastered=[], witnessed=[k], parent=parent, collector=actor, experiment="fixture",
                 admission=admission, observations=obs, map_sha256=plot, map_policy=parent,
                 map_generation=min(1,g), grid="synthetic", stop_reason="LIMIT" if g == 13 else None)
        save(root/"decisions"/f"g{g:02d}.json", h)
        history.append(h)
    frozen["decisions"] = digest(history)
    save(root/"dagger_frozen.json", dict(key="fixture", reason="LIMIT", model=student,
                                         gate_history=digest(history[:-1])))
    for name, data in (("frozen", frozen), ("history", history), ("sealed", panel), ("refresh", state)):
        save(root/(name+".json"), data)
    return history, state, rows, len(rows)+50
class ReportTests(unittest.TestCase):
    def test_end_to_end_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            history, state, rows, total = fixture(tmp)
            dest = root/"report"
            def run():
                return report.write(root, "fixture", history, state, rows, total)
            manifest = run()
            self.assertEqual(manifest, json.loads((dest/"manifest.json").read_bytes()))
            self.assertEqual(manifest["method"], "dagger")
            self.assertEqual(manifest["cells"]["mastered"], 1)
            self.assertEqual(manifest["aliases"], {"dagger": "bc"})
            with (dest/"coverage.csv").open(encoding="utf8") as f:
                coverage = list(csv.DictReader(f))
            self.assertEqual(len(coverage), 168)
            self.assertEqual(sum(int(r["refresh_n"]) for r in coverage), 20)
            with (dest/"cells.csv").open(encoding="utf8") as f:
                self.assertNotIn("refresh_n", csv.DictReader(f).fieldnames)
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
                paired = list(csv.DictReader(f))
                self.assertFalse(any(p["reference"]=="bc" for p in paired))
                pair = paired[0]
            self.assertEqual(pair["gained"], "1")
            self.assertEqual(pair["lost"], "0")
            rows.reverse()
            self.assertEqual(manifest, report.write(root, "fixture", history, state, rows, total, verify_only=True))
            self.assertEqual(manifest, run())
            (dest/"results.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "report changed"):
                run()
            self.assertEqual((dest/"results.csv").read_bytes(), b"changed")

    def test_no_mastered_and_accepted_ars(self):
        with TemporaryDirectory() as tmp:
            history, state, rows, total = fixture(tmp, accepted=True, mastered=False)
            result = report.write(tmp, "fixture", history, state, rows, total)
            self.assertEqual(result["method"], "ars")
            self.assertEqual(result["cells"]["mastered"], 0)
            with (Path(tmp)/"report/results.csv").open(encoding="utf8") as f:
                empty = next(a for a in csv.DictReader(f) if a["subset"] == "mastered")
            self.assertEqual((empty["n"], empty["hit_rate"], empty["low95"]), ("0", "", ""))

    def test_missing_duplicate_or_unpaired(self):
        with TemporaryDirectory() as tmp:
            history, state, rows, total = fixture(tmp)
            for bad in (rows[:-1], rows+[rows[0]]):
                with self.assertRaises(ValueError):
                    report.write(tmp, "fixture", history, state, bad, total+len(bad)-len(rows))
            changed = deepcopy(rows[0])
            changed["case"]["scenario"]["field"] = "different"
            with self.assertRaisesRegex(ValueError, "case drift"):
                report.write(tmp, "fixture", history, state, [changed]+rows[1:], total)
            with self.assertRaisesRegex(ValueError, "flight total"):
                report.write(tmp, "fixture", history, state, rows, total-1)
            rows[0]["row"], rows[4]["row"] = rows[4]["row"], rows[0]["row"]
            with self.assertRaises(ValueError):
                report.write(tmp, "fixture", history, state, rows, total)
            self.assertFalse((Path(tmp)/"report/manifest.json").exists())

    def test_mutated_history_is_rejected(self):
        with TemporaryDirectory() as tmp:
            history, state, rows, total = fixture(tmp)
            history[-1]["model"] = "d"*64
            state["policy_hash"] = history[-1]["model"]
            with self.assertRaisesRegex(ValueError, "frozen history"):
                report.write(tmp, "fixture", history, state, rows, total)

    def test_small_denominator(self):
        self.assertIsNone(report._metrics([])["hit_rate"])
        self.assertLess(space.wilson(4, 4)[0], .6)
        self.assertGreater(space.wilson(0, 4)[1], .4)
        self.assertGreater(report._bound(0, 8, -1, 1)[1], 0)


if __name__ == "__main__":
    unittest.main()
