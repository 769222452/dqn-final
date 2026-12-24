"""Small synthetic gate summaries and schema-valid paired outcomes. No simulation."""
import csv
from copy import deepcopy
import io
import unittest

from . import contract as t, curriculum_design as design, curriculum_report as cr, space
from .test_evidence import fixture_row


def _contents(files, key):
    return list(csv.DictReader(io.StringIO(files[key].decode("utf8"))))


def _history(full=False):
    data = []
    start = collector = cr.curriculum_source.MODEL
    metrics = dict(n=192, hits=155, failed=0, physical=0, mean_G=.5)
    for i in range(1, 13):
        gate = dict(accepted=False, reasons=["NO_RETURN_GAIN"], rescued=2, lost=2,
                    parent_metrics=metrics, candidate_metrics=metrics)
        depths = design.depths(min(i, 3)) if full else dict(design.depths(), short=min(i, 2))
        candidate = t.digest(i)
        data.append(dict(generation=i, collector=collector, collector_metrics=metrics,
                         candidate=candidate, gate=gate, champion_before=start, champion_after=start,
                         depths=depths))
        collector = candidate
    return data


@unittest.skipUnless(space.CENTER_ONLY, "center profile only")
class CurriculumReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points = design.sample(design.depths(), 0, "evaluation")
        cls.history = _history()
        start = cr.curriculum_source.MODEL
        models = dict(start=start, champion=start, latest=cls.history[-1]["candidate"], teacher=None)
        cls.frozen = dict(experiment=t.digest("synthetic"), models=models, applied=start,
                          teacher_sha=t.c.teacher_model()["sha256"], panel_sha=t.digest(cls.points),
                          history_sha=t.digest(cls.history))
        cls.rows = {role: [fixture_row(p, role, cls.frozen, hit=i != 0)
                           for i, p in enumerate(cls.points)] for role in models}
        cls.rows["latest"][0] = fixture_row(cls.points[0], "latest", cls.frozen)
        for i, reason in enumerate(("NOT_CERTIFIED", "TRUTH_VIOLATION", "EXECUTION_REFUSED:audit",
                                    "OUT_OF_DOMAIN:DomainExit"), 1):
            cls.rows["latest"][i] = fixture_row(cls.points[i], "latest", cls.frozen, reason=reason)
        cls.rows["latest"].reverse()

    def test_pairing_denominators_and_same_sha(self):
        files = cr.render(self.points, self.rows, self.history, self.frozen)
        self.assertEqual(len(_contents(files, "cases.csv")), 4*672)
        self.assertEqual(len(_contents(files, "generations.csv")), 12)
        self.assertIn("保留起点策略", files["report_zh.md"].decode())
        results = {r["group"]: r for r in _contents(files, "results.csv") if r["role"] == "latest"}
        self.assertEqual({k: int(r["n"]) for k, r in results.items()},
                         dict(dict.fromkeys(cr.CELLS, 42), **dict.fromkeys(design.SIDES, 126),
                              all=672, center=168, outer=504, opened=378, unopened=294))
        for k in ("physical", "certification_rejected", "execution_rejected", "domain_exit"):
            self.assertEqual(results["all"][k], "1")
        pairs = _contents(files, "paired.csv")
        self.assertEqual(len(pairs), len(results)*6)
        by_pair = {(p["left"], p["right"]): p for p in pairs if p["group"] == "all"}
        self.assertEqual(by_pair["champion", "start"]["same_sha"], "True")
        self.assertEqual(by_pair["champion", "teacher"]["same_sha"], "False")
        p = by_pair["latest", "start"]
        self.assertEqual((p["gained"], p["lost"], p["new_physical"]), ("1", "4", "1"))

    def test_no_empty_extrapolation_group(self):
        history = _history(full=True)
        frozen = dict(self.frozen, history_sha=t.digest(history))
        files = cr.render(self.points, self.rows, history, frozen)
        for name in ("results.csv", "paired.csv"):
            self.assertNotIn("unopened", files[name].decode())

    def test_reject_duplicate_missing_or_foreign_outcome(self):
        first, *rest = self.rows["start"]
        for values in (rest, [rest[0], *rest], [dict(first, hit=True), *rest],
                       [dict(first, controller=self.rows["teacher"][0]["controller"]), *rest]):
            with self.assertRaises(ValueError):
                cr.render(self.points, dict(self.rows, start=values), self.history, self.frozen)
        teacher = self.rows["teacher"][:]
        teacher[0] = dict(teacher[0], controller=dict(teacher[0]["controller"], teacher_sha256="a"*64))
        with self.assertRaises(ValueError):
            cr.render(self.points, dict(self.rows, teacher=teacher), self.history, self.frozen)

    def test_reject_drift_and_relabeling(self):
        for key in ("applied", "panel_sha", "teacher_sha", "history_sha", "accepted", "depths"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                cr.render(self.points, self.rows, self.history, dict(self.frozen, **{key: "f"*64}))
        history = deepcopy(self.history)
        history[-1]["depths"]["short"] = 1
        with self.assertRaises(ValueError):
            cr.render(self.points, self.rows, history, dict(self.frozen, history_sha=t.digest(history)))
        points = [dict(self.points[0], depth=9), *self.points[1:]]
        with self.assertRaises(ValueError):
            cr.render(points, self.rows, self.history, dict(self.frozen, panel_sha=t.digest(points)))


if __name__ == "__main__":
    unittest.main()
