"""Fixed-permission training and archive invariants, without a simulator."""
import unittest
from copy import deepcopy
from unittest.mock import patch

from .arm import FIXED
from . import learn as m, trajectory, flights
from .test_learn import EXPERIMENT, label, visit


def fixed_visit(i, split, parent=None):
    p = visit(i, split, parent=parent)
    goal = p["case"]["target"]
    xy = goal["range_km"], goal["speed_mps"]
    for role in ("teacher", "student"):
        d = p[role]
        if not d:
            continue
        d["row"]["controller"].update(morph=False, geometry=m.ca.LOCK)
        d["row"]["n_switches"] = 0
        prev = m.pc.U0.tolist()
        for j in range(25):
            raw = ([.70, .70, .70] if not j else [.71, .72, .73]) + [0.] * 3
            status = "FEASIBLE_HOLD" if raw == prev else "ACCEPTED_IMPROVEMENT"
            d["labels"][j] = label(48*j, xy, prev, raw, status)
            prev = raw if role == "teacher" else [.75, .75, .75, 0., 0., 0.]
            d["plans"][j] = [48*j, prev]
    return p


@unittest.skipUnless(FIXED, "run in a separate ADAPTIVE17_ARM=fixed process")
class FixedTraining(unittest.TestCase):
    def setUp(self):
        spec = deepcopy(m.SPEC)
        spec["bc"]["steps"] = spec["dagger"]["steps"] = 8
        spec["optimizer"].update(batch=24, eval_every=4)
        mock = patch.object(m, "SPEC", spec)
        mock.start()
        self.addCleanup(mock.stop)

    def test_fixed_bc_dagger_and_permission(self):
        rows = [fixed_visit(i, "fit" if i < 4 else "hold") for i in range(6)]
        teacher_fit, _ = m.fit(rows, None, 0, EXPERIMENT)
        rows.extend(fixed_visit(i, split, teacher_fit) for i, split in [(8, "fit"), (9, "hold")])
        student, _ = m.fit(rows, teacher_fit, 1, EXPERIMENT)
        for policy in (teacher_fit, student):
            self.assertEqual(policy["fit_identity"]["arm"], "fixed")
            self.assertEqual(policy["fit_identity"]["geometry_lock"], m.ca.LOCK)
            self.assertEqual(policy["obs_mean"][-3:], [0.]*3)
            for h in m.HEADS:
                self.assertEqual(len(policy[h+"_diagnostics"]["train_rmse"]), 3)
                self.assertFalse(m.np.any(m.np.asarray(policy[h+"_head"][-2])[:, 3:]))
                self.assertEqual(policy[h+"_head"][-1][3:], [0.]*3)
        wrong = deepcopy(student)
        wrong["correction_head"][-2][3][4] = 1e-7
        with self.assertRaisesRegex(ValueError, "inactive"):
            m.check_arm(wrong)
        wrong = deepcopy(student)
        del wrong["fit_identity"]["geometry_lock"]
        with self.assertRaisesRegex(ValueError, "geometry permission"):
            m.check_arm(wrong)

    def test_inactive_targets_cannot_change_weights_or_holdout(self):
        x = m.np.arange(120, dtype=float).reshape(4, 30)/120.
        w = m.np.full(4, .25)
        cfg = dict(m.SPEC["optimizer"], **m.SPEC["bc"])
        def train(value):
            y = m.np.full((4, 6), .2)
            y[:, 3:] = value
            xy = (x, y, w)
            return m._optimize(xy, xy, None, "plan", 0, cfg)
        self.assertEqual(train(0.), train(1.))

    def test_unusable_teacher_visit_still_checked(self):
        d = fixed_visit(7, "fit")
        row = d["teacher"]
        row["labels"][2][2][-1] = .1
        with self.assertRaisesRegex(ValueError, "fixed teacher visit"):
            m._check_flight(row, d["case"], None)

    def test_all_fixed_action_ids_and_execution_lock(self):
        deltas = m.c.CFG["actions"]["cl_levels"]
        u = m.pc.U0.tolist()
        d = dict(plans=[[0, u]], row=dict(n_switches=0), start_index=1262,
                 requests=[dict(morph=False, continuous_w=0., requested_w=0., action=0,
                                delta_cl=deltas[0], retained=u, capped=u)],
                 execution=[dict(source=1262, target=1262, switches=0, requested_w=0.)])
        req = d["requests"][0]
        for idx, v in enumerate(deltas):
            req.update(action=idx, delta_cl=v)
            trajectory._fixed_commands(d, None, deltas)
        req["action"] *= 6
        with self.assertRaisesRegex(ValueError, "action ID"):
            trajectory._fixed_commands(d, None, deltas)
        req["action"] = len(deltas)-1
        d["execution"][0]["target"] = 1261
        with self.assertRaisesRegex(ValueError, "geometry changed"):
            trajectory._fixed_commands(d, None, deltas)

    def test_teacher_flight_has_no_selector_override(self):
        from types import SimpleNamespace
        sim = SimpleNamespace(start=1262, db=SimpleNamespace())
        with patch.object(flights.c, "clear"), patch.object(flights.ca, "runtime", return_value=sim), \
                patch.object(flights.ca, "fly", return_value={}) as fly:
            flights.simulate({}, None, flights.c.LABEL)
            fly.assert_called_once_with({}, flights.c.LABEL, None, False)
            self.assertNotIn("generate", vars(sim.db))
