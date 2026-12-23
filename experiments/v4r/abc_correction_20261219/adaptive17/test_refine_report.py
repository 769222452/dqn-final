"""Synthetic paired outcomes on the prospective refinement draws. No flights."""
import csv
import io
import unittest

from . import space

if space.CENTER_ONLY:
    from . import refine_design as design, refine_report as report
    from .test_evidence import fixture_row


def fixture_panels():
    cohorts = design.cohorts()
    frozen = dict(models={m: ("b" if m.startswith("student") else "a") * 64 for m in design.METHODS})
    panels = {}
    for split in ("admit", "evaluation"):
        rows = panels[split] = {m: [] for m in design.METHODS}
        for i, point in enumerate(cohorts[split]):
            for m in rows:
                hit, reason = True, "END"
                start, duration = None, None
                if m in ("student_full", "ars_full"):
                    start, duration = 0, 1200
                if m == "student_full":
                    hit = i >= 2
                    if i == 4 and split == "evaluation":
                        reason = "NOT_CERTIFIED"
                if m == "adaptive":
                    hit = i != 3
                    if i == 2:
                        reason = "TRUTH_VIOLATION"
                if m == "ars_constant" or m == "adaptive" and i % 2:
                    start, duration = 96, 288
                row = fixture_row(point, m, frozen, hit=hit, reason=reason)
                rows[m].append(dict(row, start_s=start, duration_s=duration))
    return panels


def records(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf8"))))


@unittest.skipUnless(space.CENTER_ONLY, "set ADAPTIVE17_PROFILE=center")
class RefinementReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels = fixture_panels()
        cls.selection = dict(constant="a08", chosen=0)
        cls.decision = dict(selected="student_full", reasons=["NEW_PHYSICAL_EVENT", "NO_HIT_GAIN"])

    def test_frozen_choice_and_paired_contrasts(self):
        output = report.render(self.panels, self.selection, self.decision)
        reordered = {k: dict(reversed(list(v.items()))) for k, v in reversed(list(self.panels.items()))}
        self.assertEqual(report.render(reordered, self.selection, self.decision), output)
        text = output["report_zh.md"].decode("utf8")
        for word in ("学生全程", "669/672", "未运行正式测试集", "训练种子 17", "NEW_PHYSICAL_EVENT",
                     "96 s", "288 s", "336/672 例未启用", "Hoeffding"):
            self.assertIn(word, text)
        cases = records(output["cases.csv"])
        self.assertEqual(len(cases), 6 * (192 + 672))
        self.assertEqual([r["method"] for r in cases[:6]], list(design.METHODS))
        self.assertEqual(cases[11]["start_s"], "96")
        results = {(r["panel"], r["method"]): r for r in records(output["results.csv"])}
        self.assertEqual(len(results), 12)
        base = results["evaluation", "student_full"]
        self.assertEqual((base["selected"], base["certification_rejected"]), ("True", "1"))
        a = results["evaluation", "adaptive"]
        self.assertEqual((a["selected"], a["n"], a["hits"], a["failed"], a["physical"]),
                         ("False", "672", "670", "1", "1"))
        self.assertAlmostEqual(float(a["mae_range_km"]), 20 / 671)
        self.assertAlmostEqual(float(a["mean_G"]), (670 - 1 - 4) / 672)
        pairs = {(r["panel"], r["method"], r["reference"]): r for r in records(output["paired.csv"])}
        for split, n in (("admit", 192), ("evaluation", 672)):
            for method in design.METHODS:
                for ref in ("student_full", "ars", "ars_full", "ars_constant"):
                    if method != ref and (method == "adaptive" or ref in ("student_full", "ars")):
                        self.assertEqual(int(pairs[split, method, ref]["n"]), n)
        p = pairs["evaluation", "adaptive", "student_full"]
        self.assertEqual((p["gained"], p["lost"], p["new_failed"], p["new_physical"]), ("3", "2", "1", "1"))
        self.assertAlmostEqual(float(p["hit_rate_delta"]), 1 / 672)
        self.assertAlmostEqual(float(p["mean_G_delta"]), 2 / 672)
        self.assertLess(float(p["hit_low95"]), 0)
        self.assertGreater(float(p["G_high95"]), 2 / 672)

    def test_fallback_with_no_window(self):
        panels = {s: dict(v, adaptive=v["ars"], ars_constant=v["ars"]) for s, v in self.panels.items()}
        output = report.render(panels, dict(chosen=None, constant="base"), self.decision)
        text = output["report_zh.md"].decode("utf8")
        self.assertIn("672/672 例未启用", text)
        self.assertIn("无合格方案", text)
        self.assertIn("base（不启用）", text)

    def test_no_completions_and_accepted_candidate(self):
        panels = {s: dict(v, adaptive=v["ars"]) for s, v in self.panels.items()}
        panels["evaluation"]["student"] = [
            fixture_row(p, "student", dict(models={"student": "b"*64}), reason="NOT_CERTIFIED")
            | dict(start_s=None, duration_s=None) for p in design.cohorts()["evaluation"]]
        output = report.render(panels, self.selection, dict(selected="adaptive", reasons=[]))
        self.assertIn("自适应方案通过采纳检查", output["report_zh.md"].decode("utf8"))
        student = next(r for r in records(output["results.csv"])
                       if r["method"] == "student" and r["panel"] == "evaluation")
        self.assertEqual((student["completed"], student["mae_range_km"], student["mae_speed_mps"]),
                         ("0", "", ""))
        self.assertEqual((student["failed"], student["mean_G"]), ("672", "-4.0"))

    def test_reject_wrong_denominators_pairing_and_outcomes(self):
        rows = self.panels["admit"]
        a = rows["adaptive"]
        missing = dict(rows)
        del missing["ars"]
        bad = [missing, dict(rows, adaptive=a[:-1]), dict(rows, adaptive=a[::-1]),
               {m: [v[1], *v[1:]] for m, v in rows.items()},
               {m: [dict(v[0], target_range_km=2249.), *v[1:]] for m, v in rows.items()}]
        for change in (dict(seed=123), dict(hit=False), dict(G=float("nan")),
                       dict(scenario_id="L2_123"), dict(duration_s=96)):
            bad.append(dict(rows, adaptive=[dict(a[0], **change), *a[1:]]))
        for i, changed in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(ValueError):
                report.render(dict(self.panels, admit=changed), self.selection, self.decision)


if __name__ == "__main__":
    unittest.main()
