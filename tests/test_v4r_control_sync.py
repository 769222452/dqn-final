"""Standard-library contract tests for the standalone V4R replay CLI."""
import copy
import csv
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import unittest
from unittest.mock import patch

SPEC = spec_from_file_location("control_entry", Path(__file__).resolve().parents[1] / "run_v4r_control.py")
cli = module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.panels, cls.recipes = cli.verify()

    def test_parent_and_recipes(self):
        self.assertEqual(cli.digest(self.model), "755ee8c30ffdabd757aa6ff222dd722a26fc27cea0f420be66f057226e07afb1")
        self.assertEqual(self.recipes["K"]["version"], 81)
        self.assertEqual(self.recipes["L"]["version"], 83)
        self.assertNotEqual(self.recipes["F"]["config"], self.recipes["K"]["config"])

    def test_registered_development_only(self):
        self.assertEqual(cli.find_case(self.panels, "764830202")[0], "refine")
        self.assertEqual(cli.find_case(self.panels, "764780130")[0], "dev")
        self.assertEqual(len({x["seed"] for s in self.panels.values() for x in s["tasks"]}), 1360)
        with self.assertRaises(ValueError):
            cli.find_case(self.panels, "not-registered")
        bad = copy.deepcopy(self.panels)
        bad["dev"]["tasks"].append(bad["refine"]["tasks"][0])
        with self.assertRaises(ValueError):
            cli.find_case(bad, bad["refine"]["tasks"][0]["seed"])

    def test_tamper(self):
        with patch.object(cli, "LOCK_SHA", "0" * 64), self.assertRaises(ValueError):
            cli.verify()

    def test_archive_flags_a_changed_discrete_result_and_sequence(self):
        path = cli.REPORTS / "paired/refine/endpoints.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            row = next(r for r in csv.DictReader(stream) if r["key"] == "764830202_L")
        for k in ("d", "v", "G", "q_peak_kpa", "time"):
            row[k] = float(row[k])
        check = cli.compare_archive("refine", "764830202", "L", row)
        self.assertTrue(check["sequence_exact"])
        self.assertEqual(check["different_fields"], [])
        row.update(hit=0, sequence="altered")
        check = cli.compare_archive("refine", "764830202", "L", row)
        self.assertEqual(check["different_fields"], ["hit"])
        self.assertFalse(check["sequence_exact"])

    def test_unmeasured_comparison_is_absent(self):
        self.assertIsNone(cli.compare_archive("dev", "764780130", "T", {}))
        with self.assertRaises(ValueError):
            cli.compare_archive("refine", "not-registered", "L", {})


if __name__ == "__main__":
    unittest.main()
