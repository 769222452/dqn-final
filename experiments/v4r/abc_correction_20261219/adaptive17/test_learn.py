"""Non-flight tests for the actual label validator, optimizer and policy contract."""
import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from . import learn as m

pc, np = m.pc, m.np
EXPERIMENT = "a"*64


def label(t, goal, prev, raw, status="ACCEPTED_IMPROVEMENT", clip_ok=True):
    x = [0.]*pc.OBS_DIM
    x[3] = t/1200.
    x[11:13] = [a/1000. for a in goal]
    x[19 + int(t >= 400) + int(t >= 800)] = 1.
    x[-6:] = prev
    target = pc._executable_target(prev, raw).tolist() if t else raw
    detail = dict(t=t, initial_plan=prev, final_plan=raw, raw_delta=(np.array(raw)-prev).tolist(),
                  training_target=target, teacher_status=status, base_feasible=status != "FAILED_HOLD",
                  base_complete=True, accepted_candidates=int(status == "ACCEPTED_IMPROVEMENT"),
                  stop_reason="NO_ACCEPTABLE_STEP", label_role="correction" if t else "absolute_plan",
                  executable_delta=(np.array(target)-prev).tolist() if t else None)
    if target != raw:
        end = list(goal)
        evidence = dict(feasible=True, complete=True, endpoint=end, score=0.)
        detail["clip_validation"] = dict(
            performed=True, comparison="same_state_nominal_prediction_scale_1km_10mps",
            target_range_km=goal[0], target_speed_mps=goal[1], base=evidence,
            training_target=dict(evidence, feasible=clip_ok), nonworsening_or_feasibility_gain=clip_ok)
        if not clip_ok:
            status = "CLIPPED_TARGET_REJECTED"
    else:
        detail["clip_validation"] = dict(performed=False, reason="NO_CLIPPING" if t else "ABSOLUTE_PLAN_NO_DELTA")
    detail["status"] = status
    return [x, raw, target, status, detail]


def visit(i, split="fit", teacher_hit=True, parent=None, goal=None, generation=1):
    goal = goal or (2240.+i, 1450.+i)
    name = f"t{i}_0"
    case = dict(case_id=name, split=split, scenario_id=f"L2_{i}", scenario=dict(seed=i, level="L2"),
                target=dict(name=name, range_km=goal[0], speed_mps=goal[1]))

    def sample(actor, hit):
        ctrl = dict(kind=m.ca.LABEL, geometry=None, morph=True, teacher_cycles=25, cycles=25,
                    teacher_sha256=m.c.teacher_model()["sha256"], certifier_q_margin=m.c.Q)
        if actor is not None:
            ctrl["policy_sha256"] = actor["sha256"]
        row = dict(case_id=name, level="L2", seed=i, scenario_id=case["scenario_id"], target=name,
                   target_range_km=goal[0], target_speed_mps=goal[1], method=m.ca.LABEL, controller=ctrl,
                   evidence_stats=dict(attempted_steps=400, oracle_attempts=0, oracle_accepted=0,
                                       oracle_solver_calls={"pre": 0, "post": 0}),
                   t_end=1200., reason="END", hit=hit, G=1. if hit else -.5,
                   failure_category="COMPLETED_HIT" if hit else "COMPLETED_MISS", failed=False,
                   range_km=goal[0]+(0. if hit else 10.), V_end=goal[1],
                   dD_km=0. if hit else 10., dV_mps=0.)
        prev, plans, labels = pc.U0.tolist(), [], []
        for j in range(25):
            raw = [.7, .7, .7, .18, .18, .18] if not j else [.71, .72, .73, .2, .21, .22]
            status = "FEASIBLE_HOLD" if raw == prev else "ACCEPTED_IMPROVEMENT"
            labels.append(label(48*j, goal, prev, raw, status))
            prev = raw if actor is None else [.75, .75, .75, .25, .25, .25]
            plans.append([48*j, prev])
        return dict(row=row, labels=labels, plans=plans)

    return dict(generation=generation if parent else 0, case=case, split=split, cell="center",
                teacher=sample(None, teacher_hit), student=sample(parent, not teacher_hit) if parent else None)


def history():
    return [visit(i, "fit" if i < 4 else "hold") for i in range(6)]


class LearnTests(unittest.TestCase):
    def setUp(self):
        # Reduce only the number of updates in these synthetic optimizer checks.
        spec = deepcopy(m.SPEC)
        spec["bc"]["steps"] = spec["dagger"]["steps"] = 16
        spec["optimizer"].update(batch=32, eval_every=4)
        patcher = patch.object(m, "SPEC", spec)
        patcher.start()
        self.addCleanup(patcher.stop)
        # A training test must never invoke the simulation, even during validation.
        for method in ("fly", "runtime"):
            guard = patch.object(m.ca, method, side_effect=AssertionError("simulation during fitting"))
            guard.start()
            self.addCleanup(guard.stop)

    def test_two_full_heads_warm_start_and_frozen_scale(self):
        rows = history()
        bc, before = m.fit(rows, None, 0, EXPERIMENT)
        self.assertEqual(bc, pc.verify_policy(json.loads(json.dumps(bc, allow_nan=False)), cfg=m.c.CFG))
        self.assertEqual(bc, m.fit(rows[::-1], None, 0, EXPERIMENT)[0])
        original = deepcopy(bc)
        for h in m.HEADS:
            head = bc[h+"_head"]
            rng = np.random.default_rng(before[h]["seed"])
            start = pc.init(rng, before[h]["sizes"])
            self.assertTrue(all(not np.array_equal(a, b) for a, b in zip(head, start)))
        rows += [visit(6, parent=bc, goal=(2450., 1600.)), visit(7, "hold", parent=bc)]
        nxt, info = m.fit(rows, bc, 1, EXPERIMENT)
        self.assertEqual(original, bc)
        self.assertEqual(nxt["fit_identity"]["parent"], bc["sha256"])
        self.assertEqual(nxt["obs_mean"], bc["obs_mean"])
        self.assertEqual(nxt["obs_std"], bc["obs_std"])
        for h in m.HEADS:
            self.assertEqual(info[h]["initialized_from"], m.c.digest(bc[h+"_head"]))
            self.assertAlmostEqual(info["weights"]["train_"+h]["current_mass"], .5)
        self.assertEqual(info["counts"]["total_plans"], 200)
        self.assertEqual(nxt["label_training"]["train_plan_labels"], 5)
        json.dumps(info, allow_nan=False)

    def test_invalid_labels_excluded_in_both_folds(self):
        rows = history()
        for item in rows:
            d = item["teacher"]
            goal = (d["row"]["target_range_km"], d["row"]["target_speed_mps"])
            for j, status in [(2, "FAILED_HOLD"), (3, "NOMINAL_CANDIDATE_ONLY")]:
                prev = d["plans"][j-1][1]
                d["labels"][j] = label(48*j, goal, prev, prev, status)
        policy, info = m.fit(rows, None, 0, EXPERIMENT)
        self.assertEqual(info["decisions"]["invalid_status"], 12)
        self.assertEqual(policy["fit_counts"]["excluded_plans"], 12)
        self.assertEqual(policy["label_training"]["holdout_correction_labels"], 44)

    def test_clipped_targets_and_provenance(self):
        rows = history()
        actor = {"sha256": "e"*64, "fit_identity": {"plan_data": []}}
        new = visit(8, parent=actor)
        rows.append(new)
        d = new["student"]
        raw = [.5, .75, .75, .25, .25, .25]
        for j in (1, 2):
            d["labels"][j] = label(48*j, (2248., 1458.), d["plans"][j-1][1], raw, clip_ok=j == 1)
        data, *_, info = m._prepare(rows, actor, 1)
        self.assertEqual(info["status_counts"]["CLIPPED_TARGET_REJECTED"], 1)
        self.assertEqual(info["decisions"]["invalid_status"], 1)
        y = next(r[-1] for r in data["fit", "correction"] if r[0] == 1)
        np.testing.assert_allclose(y, [0., .5, .5, .5, .5, .5], atol=1e-12)
        d["labels"][1][4]["clip_validation"]["performed"] = False
        with self.assertRaises(ValueError):
            m._prepare(rows, actor, 1)

    def test_student_success_excluded_and_duplicates_counted(self):
        rows = history()
        bc, _ = m.fit(rows, None, 0, EXPERIMENT)
        rows += [visit(6, teacher_hit=False, parent=bc), visit(0, parent=bc)]
        result, info = m.fit(rows, bc, 1, EXPERIMENT)
        self.assertEqual(info["decisions"]["protect_student"], 25)
        self.assertEqual(info["decisions"]["duplicate"], 1)
        self.assertEqual(result["fit_counts"]["excluded_flights"], 1)
        rows[-1]["student"]["row"]["controller"]["policy_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "collector"):
            m.fit(rows, bc, 1, EXPERIMENT)

    def test_hold_cannot_change_scale_or_cross_folds(self):
        base, _ = m.fit(history(), None, 0, EXPERIMENT)
        varied = history()[:-1] + [visit(5, "hold", goal=(2400., 1650.))]
        policy, _ = m.fit(varied, None, 0, EXPERIMENT)
        self.assertEqual(policy["obs_mean"], base["obs_mean"])
        self.assertEqual(policy["obs_std"], base["obs_std"])
        varied[-1] = visit(5, "hold", goal=(2240., 1450.))
        with self.assertRaisesRegex(ValueError, "leakage"):
            m.fit(varied, None, 0, EXPERIMENT)
        with self.assertRaisesRegex(ValueError, "no eligible"):
            m.fit([visit(0), visit(1, "hold", teacher_hit=False)], None, 0, EXPERIMENT)

    def test_weighting(self):
        rows = [(0, "A", 1, "a", False)]*3 + [(0, "A", 1, "b", False),
                (0, "A", 2, "c", False), (0, "B", 3, "d", False),
                (1, "A", 4, "e", True), (1, "A", 5, "f", False)]
        w = m._weights(rows, 1, True)
        np.testing.assert_allclose(w, [1/48]*3 + [1/16, 1/8, 1/4, 1/3, 1/6])
        h = m._weights(rows, 1, False)
        self.assertAlmostEqual(h[5], .5)
        self.assertAlmostEqual(h[-1], h[-2])

    def test_tamper_and_history_continuity(self):
        rows = history()
        policy, _ = m.fit(rows, None, 0, EXPERIMENT)
        rows += [visit(6, parent=policy)]
        rows[0]["cell"] = "changed"
        with self.assertRaisesRegex(ValueError, "history changed"):
            m.fit(rows, policy, 1, EXPERIMENT)
        rows[0]["teacher"]["labels"][2][4]["base_feasible"] = False
        with self.assertRaisesRegex(ValueError, "unqualified hold"):
            m.fit(rows, policy, 1, EXPERIMENT)


if __name__ == "__main__":
    unittest.main()
