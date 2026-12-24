"""Sealed test panels use synthetic outcomes. No flight or training calls."""
from copy import deepcopy
import csv
import io
import unittest

from . import contract as t, sequential_design as design, sequential_report as sr, space
from .test_evidence import fixture_row


def _fixture():
    panels = {}
    points = design.new_panels(set())
    models = {k: t.digest(k) for k in ("plan_only", "correction_only", "balanced")}
    models.update(bc=design.BC, old12=design.OLD12, champion=design.BC)
    frozen = dict(experiment=t.digest("test"), models=models,
                  panel_sha={k: t.digest(v) for k, v in points.items()})
    history = []
    collector = design.BC
    for g in range(1, 13):
        # The first two candidates fail. Only generation 3 is adopted.
        state = space.initialize()
        draws = space.propose(state, g, 192, "admit", focus=list(state["cells"]))
        admit = t.cases(draws, g, "admit")
        candidate = design.FIRST if g == 1 else t.digest(g)
        champion = models["champion"]
        a = [fixture_row(p, "champion", frozen, hit=i % 2 == 0) for i, p in enumerate(admit)]
        models["latest"] = candidate
        b = [fixture_row(p, "latest", frozen, hit=(g == 3 or i % 2 == 0)) for i, p in enumerate(admit)]
        gate = t._paired_gate(admit, a, b, design.admission(admit, g))
        if gate["accepted"]:
            models["champion"] = candidate
        history.append(dict(generation=g, collector=collector, candidate=candidate,
                            champion_before=champion, champion_after=models["champion"], gate=gate,
                            collector_metrics=None if g == 1 else t.metrics(a)))
        collector = candidate
    for split, roles in sr.ROLES.items():
        rows = {}
        for role in roles:
            rows[role] = [fixture_row(p, role, frozen, hit=i != int(role == "champion"))
                          for i, p in enumerate(points[split])]
        panels[split] = dict(points=points[split], rows=rows)
    evaluation = panels["evaluation"]
    failures = ("NOT_CERTIFIED", "TRUTH_VIOLATION", "EXECUTION_REFUSED:audit", "OUT_OF_DOMAIN:DomainExit")
    for i, reason in enumerate(failures, 2):
        evaluation["rows"]["balanced"][i] = fixture_row(evaluation["points"][i], "balanced", frozen, reason=reason)
    # Independent completion order should not alter pairing.
    evaluation["rows"]["champion"].reverse()
    return panels, history, frozen


def _csv(data, name):
    return list(csv.DictReader(io.StringIO(data[name].decode("utf8"))))


@unittest.skipUnless(space.CENTER_ONLY, "center profile only")
class SequentialReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _fixture()

    def test_full_counts_and_task_pairing(self):
        files = sr.render(*self.data)
        self.assertEqual(set(files), {"cases.csv", "paired.csv", "results.csv", "generations.csv", "report_zh.md"})
        self.assertEqual(len(_csv(files, "cases.csv")), 4*(192+672))
        self.assertEqual(len(_csv(files, "generations.csv")), 12)
        self.assertIn("第 3 轮通过采纳。", files["report_zh.md"].decode())
        results = _csv(files, "results.csv")
        self.assertEqual(len(results), 8*5)
        bal = next(r for r in results if r["role"] == "balanced" and r["cell"] == "all")
        self.assertEqual((bal["n"], bal["hits"], bal["failed"]), ("672", "667", "4"))
        for k in ("physical", "certification_rejected", "execution_rejected", "domain_exit"):
            self.assertEqual(bal[k], "1")
        pc = next(p for p in _csv(files, "paired.csv") if p["cell"] == "all"
                  and p["left"] == "champion" and p["right"] == "bc")
        self.assertEqual((pc["gained"], pc["lost"]), ("1", "1"))

    def test_identical_policy_evaluations_keep_both_roles(self):
        panels, history, frozen = deepcopy(self.data)
        frozen["models"]["balanced"] = frozen["models"]["latest"]
        for row in panels["evaluation"]["rows"]["balanced"]:
            row["controller"]["policy_sha256"] = frozen["models"]["latest"]
        pairs = _csv(sr.render(panels, history, frozen), "paired.csv")
        p = next(p for p in pairs if p["cell"] == "all" and p["left"] == "balanced" and p["right"] == "latest")
        self.assertEqual((p["same_sha"], p["n"]), ("True", "672"))

    def test_wrong_lineage_or_gate(self):
        panels, history, frozen = self.data
        for key in ("collector", "champion_before", "champion_after", "candidate"):
            h = deepcopy(history)
            h[1][key] = t.digest("wrong")
            with self.subTest(key=key), self.assertRaises(ValueError):
                sr.render(panels, h, frozen)
        h = deepcopy(history)
        h[-1]["gate"]["lost"] = 1
        with self.assertRaises(ValueError):
            sr.render(panels, h, frozen)
        with self.assertRaises(ValueError):
            sr.render(panels, history[:-1], frozen)

    def test_reject_consistently_misidentified_old_candidate(self):
        panels, history, frozen = deepcopy(self.data)
        foreign = t.digest("foreign")
        frozen["models"]["old12"] = foreign
        for row in panels["heads"]["rows"]["old12"]:
            row["controller"]["policy_sha256"] = foreign
        with self.assertRaises(ValueError):
            sr.render(panels, history, frozen)

    def test_zero_adoptions_keeps_bc_but_trains_latest(self):
        panels, history, frozen = deepcopy(self.data)
        for i, stage in enumerate(history):
            if i == 2:
                stage["gate"] = deepcopy(history[1]["gate"])
            stage["champion_before"] = stage["champion_after"] = design.BC
        frozen["models"]["champion"] = design.BC
        rows = panels["evaluation"]["rows"]
        rows["champion"] = deepcopy(rows["bc"])
        files = sr.render(panels, history, frozen)
        self.assertIn("没有候选通过采纳，保留初始 BC。", files["report_zh.md"].decode())
        latest = _csv(files, "generations.csv")[-1]
        self.assertEqual(latest["collector"], history[-2]["candidate"])
        self.assertEqual(latest["champion_after"], design.BC)

    def test_reject_missing_or_repeated_rows_and_wrong_panel(self):
        panels, history, frozen = self.data
        heads = panels["heads"]
        rows = heads["rows"]
        bc = rows["bc"]
        replacements = [dict(rows, bc=bc[1:]), dict(rows, bc=[bc[1], *bc[1:]]),
                        {k: v for k, v in rows.items() if k != "old12"}]
        for bad in replacements:
            with self.assertRaises(ValueError):
                sr.render(dict(panels, heads=dict(heads, rows=bad)), history, frozen)
        revised = deepcopy(heads["points"])
        revised[0]["cell"] = "other"
        fn = dict(frozen, panel_sha=dict(frozen["panel_sha"], heads=t.digest(revised)))
        with self.assertRaises(ValueError):
            sr.render(dict(panels, heads=dict(heads, points=revised)), history, fn)

    def test_scientific_inconsistency_or_foreign_policy(self):
        panels, history, frozen = self.data
        heads = panels["heads"]
        bc = heads["rows"]["bc"]
        wrong = dict(bc[0]["controller"], policy_sha256=t.digest("wrong"))
        for key, bad in (("controller", wrong), ("G", float("nan")), ("failure_category", "COMPLETED_HIT"),
                         ("scenario_id", "other"), ("hit", True), ("seed", 0)):
            rows = dict(heads["rows"], bc=[dict(bc[0], **{key: bad}), *bc[1:]])
            with self.subTest(key=key), self.assertRaises(ValueError):
                sr.render(dict(panels, heads=dict(heads, rows=rows)), history, frozen)


if __name__ == "__main__":
    unittest.main()
