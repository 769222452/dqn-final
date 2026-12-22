"""Synthetic visits exercise the area schedule and the real fitter without flights."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import launch  # noqa: F401
from app import batches, contract as c, fitting
from target_rl.v4r import policy_control as pc


def panel(start, n):
    cases = []
    for seed in range(start, start + n // 2):
        for slot in (0, 1):
            key = f"area_{seed}_{slot}"
            cases.append(dict(case_id=key, slot=slot, scenario_id=f"L2_{seed}",
                              scenario=dict(level="L2", seed=seed),
                              target=dict(name=key, range_km=1900 + slot, speed_mps=1250)))
    return cases


def entry(cases):
    return dict(n=len(cases), cases_sha256=c.content_hash(cases))


class TestAreaFit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "morph"
        self.train = [panel(91000000, 160), panel(91000100, 120), panel(91000200, 120)]
        self.probes = [panel(91000300, 4), panel(91000400, 6)]
        self.held = sorted({z["case_id"][:-2] for z in self.train[0][120:]})
        design = dict(rounds=3, train=list(map(entry, self.train)), probe=list(map(entry, self.probes)),
                      plan=dict(held_scenes=len(self.held)), holdout_sha256=c.content_hash(self.held))
        self.meta = dict(area_pilot=True, variant="balanced", design=design, seed=17,
                         id="area-fixture", correction_mode="uniform", teacher=c.teacher_model()["sha256"])

    def test_scope_and_round_binding(self):
        for variant, flag in [("balanced", False), ("anchored", True)]:
            other = dict(self.meta, variant=variant, area_pilot=flag)
            self.assertEqual(batches.expected_digest(other, "round_02", c.LABEL),
                             c.content_hash(self.train[0]))
            with self.assertRaises(ValueError):
                batches.expected_digest(other, "probe_v01", c.NET)
        for name in ("probe_v00", "probe_v03", "probe_v1", "probe_v02_extra"):
            with self.assertRaises(ValueError):
                batches.expected_digest(self.meta, name, c.NET)
        with self.assertRaises(ValueError):
            batches.expected_digest(self.meta, "probe_v01", c.LABEL)
        with self.assertRaises(ValueError):
            batches.expected_digest(self.meta, "round_03", c.LABEL)
        with self.assertRaisesRegex(ValueError, "unregistered cohort"):
            batches.prepare(self.root, self.meta, "round_01", c.LABEL, self.train[2], {})
        self.meta["design"]["train"][1]["n"] += 1
        with self.assertRaisesRegex(ValueError, "unregistered cohort"):
            batches.prepare(self.root, self.meta, "round_01", c.LABEL, self.train[1], {})
        self.meta["design"]["plan"]["held_scenes"] += 1
        with self.assertRaisesRegex(ValueError, "unbound internal holdout"):
            fitting.Aggregate(True, self.meta, self.held)

    def payload(self, path, case, method, binding, actor, morph):
        key = case["case_id"]
        plan = pc.U0.tolist()
        # The second feature is a sentinel to detect any holdout rows in the scaler.
        obs = [case["slot"], int(key[:-2] in self.held)] + [0.] * (pc.OBS_DIM - 8) + plan
        label = [obs, plan, plan, "FEASIBLE_HOLD"]
        row = dict(case_id=key, failure_category="COMPLETED_MISS")
        return dict(row=row, labels=[label, label]), c.content_hash(case)

    def test_cumulative_fit_and_separate_probes(self):
        agg = fitting.Aggregate(True, self.meta, self.held)
        collector = None
        with patch.object(fitting, "payload", self.payload), patch.dict(pc.TRAIN, steps=1, eval_every=1):
            for i, cases in enumerate(self.train):
                name = fitting.rname(i)
                items = batches.prepare(self.root, self.meta, name, c.LABEL, cases, collector)
                rows = [dict(case_id=z["case_id"], failure_category="COMPLETED_MISS",
                             record_sha256=c.content_hash(z)) for z in cases]
                batches.save(self.root / name / "index.json", dict(binding=items[0][4], records=rows))
                if i == 1:
                    with self.assertRaisesRegex(ValueError, "wrong collection"):
                        agg.add(self.root, i, rows, self.train[2], collector)
                agg.add(self.root, i, rows, cases, collector)
                model, counts = agg.fit(self.root, i + 1)
                self.assertEqual(counts["fitted_flights"], 120 * (i + 1))
                self.assertEqual(counts["holdout_flights"], 40)
                self.assertEqual(model["holdout_scenarios"], self.held)
                self.assertEqual(model["obs_mean"][1], 0.)
                self.assertEqual(len(agg.probe["case_ids"]), 120)
                self.assertEqual(agg.weighting["new_fit_labels"], 240)
                self.assertEqual(model["fit_identity"]["plan_data"], agg.history)
                if i == 0:
                    collector = model  # Keep v1 after a simulated v2 rejection.
            self.assertEqual([x["actor"] for x in agg.history],
                             [None, collector["sha256"], collector["sha256"]])
            for n, cases in enumerate(self.probes, 1):
                name = f"probe_v{n:02d}"
                items = batches.prepare(self.root, self.meta, name, c.NET, cases, model)
                self.assertEqual(len(items), len(cases))
                with self.assertRaisesRegex(ValueError, "unregistered cohort"):
                    batches.prepare(self.root, self.meta, name, c.NET, cases[::-1], model)
