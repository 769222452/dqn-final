"""Synthetic, full-schema records only. No controller is invoked."""
from copy import deepcopy
import unittest

from . import evidence, space
from .contract import HIST, c, cases
from certified_flight.diagnostics import MARGIN_NAMES


def fixture_row(point, method, frozen, *, hit=True, reason="END"):
    case = point["case"]
    teacher, target = method == "teacher", case["target"]
    complete = reason == "END"
    physical = reason == "TRUTH_VIOLATION"
    domain = reason == "OUT_OF_DOMAIN:DomainExit"
    hit = complete and hit
    n = 400 if complete else 1
    attempted = n + int(not complete and not physical)
    ctrl = dict(kind=c.LABEL if teacher else c.NET, geometry=None, morph=True, certifier_q_margin=c.Q,
                cycles=(attempted+15)//16)
    if teacher:
        ctrl.update(teacher_sha256=frozen["teacher_sha"], teacher_cycles=ctrl["cycles"],
                    teacher_s=.1, optimization_wall_s=.1, predictions=ctrl["cycles"])
    else:
        ctrl.update(policy_sha256=frozen["models"][method], inference_wall_s=.01)
    channels = {"FAST_APPROXIMATE": n}
    margins = dict.fromkeys(MARGIN_NAMES, .2)
    if physical:
        margins["altitude_lower"] = -.1
    stats = dict(attempted_steps=attempted, committed_steps=n, minimum_margins=margins,
                 actual_truth_violation_steps=int(physical), nominal_audit_rejections=int(reason == "NOT_CERTIFIED"),
                 oracle_attempts=0, oracle_accepted=0, oracle_solver_calls={"pre": 0, "post": 0},
                 channels=channels, attempted_certificates=attempted, certificate_passes=n)
    if complete:
        category = "COMPLETED_HIT" if hit else "COMPLETED_MISS"
    elif physical:
        category = "PHYSICAL_CONSTRAINT_VIOLATION"
    elif domain:
        category = "AERODYNAMIC_MODEL_DOMAIN_EXIT"
    else:
        category = "CERTIFICATION_REJECTED" if reason == "NOT_CERTIFIED" else "EXECUTION_REJECTED"
    distance = target["range_km"] + (0 if hit else 20) if complete else 5.
    dr = distance - target["range_km"]
    reward = (1. if hit else -1.) if complete else -4.
    return dict(case_id=case["case_id"], scenario_id=case["scenario_id"], level="L2",
                seed=case["scenario"]["seed"], stratum="0", method=ctrl["kind"], controller=ctrl,
                target=target["name"], target_range_km=target["range_km"], target_speed_mps=target["speed_mps"],
                range_km=distance, V_end=target["speed_mps"], h_end=23000., dD_km=dr, dD=dr, dV_mps=0., dV=0.,
                hit=hit, failed=not complete, total_failure=not complete, feasible=complete, reason=reason,
                failure_category=category, physical_violation=physical, aerodynamic_domain_exit=domain,
                numerical_failure=False, exception=None, G=reward, G_end=reward, wall_s=2., t_end=3*n,
                violated_constraints=["altitude_lower"] if physical else [], min_margin=min(margins.values()),
                evidence_stats=stats, channels=channels, n_switches=0)


def fixture_panel(accepted=False):
    panel = cases(space.independent(), 0, "final")
    models = dict(HIST, bc="b"*64, dagger="b"*64)
    if accepted:
        models["ars"] = "a"*64
    frozen = dict(key="fixture", teacher_sha=c.teacher_model()["sha256"], models=models,
                  original_independent_sha=c.sha(c.encode(panel)), applied=models.get("ars", models["dagger"]))
    records = []
    for i, point in enumerate(panel):
        for method in ("teacher", *models):
            reason = "NOT_CERTIFIED" if i == 0 and method == "teacher" else "END"
            row = fixture_row(point, method, frozen, hit=i % 2 == 0, reason=reason)
            records.append(dict(method=method, cell=point["cell"], case=point["case"], row=row))
    return records, panel, frozen


class IndependentEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.panel, cls.frozen = fixture_panel()

    def reject(self, changed, *, index=0):
        rows = self.records.copy()
        rows[index] = changed
        with self.assertRaises(ValueError):
            evidence.validate_final(rows, self.panel, self.frozen)

    def test_scientific_outcomes_and_shared_weights(self):
        rows = self.records.copy()
        for i, reason in enumerate(("NOT_CERTIFIED", "TRUTH_VIOLATION", "EXECUTION_REFUSED:audit",
                                    "OUT_OF_DOMAIN:DomainExit")):
            item = rows[i]
            rows[i] = dict(item, row=fixture_row(self.panel[0], item["method"], self.frozen, reason=reason))
        self.assertEqual(evidence.validate_final(rows[::-1], self.panel, self.frozen), {"dagger": "bc"})

    def test_swapping_same_case_controller_or_policy_is_rejected(self):
        teacher, v15, prior = self.records[:3]
        self.reject(dict(teacher, row=v15["row"]))
        self.reject(dict(v15, row=prior["row"]), index=1)
        for actor in ({"geometry": "locked"}, {"teacher_sha256": "f"*64}, {"morph": False},
                      {"certifier_q_margin": 1.}):
            with self.subTest(actor=actor):
                item = deepcopy(teacher)
                item["row"]["controller"].update(actor)
                self.reject(item)

    def test_reject_contradictory_or_nonfinite_terminal(self):
        first = self.records[0]
        for changes in ({"G": 1., "G_end": 1.}, {"failure_category": "COMPLETED_MISS"}, {"reason": "END"},
                        {"physical_violation": True}, {"t_end": 42.}, {"dV": 3., "dV_mps": 3.},
                        {"min_margin": float("nan")}, {"failed": 1}, {"violated_constraints": ["mach_lower"]}):
            with self.subTest(changes=changes):
                self.reject(dict(first, row=dict(first["row"], **changes)))

    def test_reject_omitted_or_unpaired_row_and_panel_drift(self):
        for rows in (self.records[:-1], [self.records[1], *self.records[1:]]):
            with self.assertRaises(ValueError):
                evidence.validate_final(rows, self.panel, self.frozen)
        changed = deepcopy(self.records[0])
        changed["case"]["scenario"]["dh"] += 1.
        self.reject(changed)
        panel = deepcopy(self.panel)
        panel[0]["case"]["scenario"]["dh"] += 1.
        with self.assertRaises(ValueError):
            evidence.validate_final(self.records, panel, dict(self.frozen, original_independent_sha=c.sha(c.encode(panel))))

    def test_reject_wrong_freeze(self):
        for changes in ({"teacher_sha": "f"*64}, {"applied": "a"*64},
                        {"models": dict(self.frozen["models"], v15="a"*64)},
                        {"original_independent_sha": "0"*64}):
            with self.assertRaises(ValueError):
                evidence.validate_final(self.records, self.panel, dict(self.frozen, **changes))

    def test_reject_impossible_execution_counts(self):
        teacher = self.records[0]
        self.reject(dict(teacher, row=dict(teacher["row"], n_switches=2)))
        item = deepcopy(teacher)
        for field in ("attempted_certificates", "certificate_passes"):
            item["row"]["evidence_stats"].pop(field)
        self.reject(item)
        row = fixture_row(self.panel[0], "teacher", self.frozen, reason="TRUTH_VIOLATION")
        row["evidence_stats"].update(actual_truth_violation_steps=2, committed_steps=2, attempted_steps=2,
                                     attempted_certificates=2, certificate_passes=2)
        row["channels"]["FAST_APPROXIMATE"] = 2
        row["t_end"] = 6
        self.reject(dict(teacher, row=row))


if __name__ == "__main__":
    unittest.main()
