"""Non-flight checks. Every outcome in the synthetic panels is a test fixture."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import unittest

from . import space


A, B = "a" * 64, "b" * 64


def point(s, v, source="learn", **metadata):
    return dict(cell=space.locate(s, v), range_km=s, speed_mps=v, source=source, **metadata)


def record(p, seed, actor=None, teacher=False, student=False, failed=False, split="fit"):
    key = f"synthetic_{split}_{seed}_0"
    case = dict(case_id=key, scenario_id=f"L2_{seed}", split=split, scenario=dict(seed=seed, level="L2"),
                target=dict(name=key, range_km=p["range_km"], speed_mps=p["speed_mps"]))
    def flight(hit, policy, rejected):
        cat = "CERTIFICATION_REJECTED" if rejected else "COMPLETED_HIT" if hit else "COMPLETED_MISS"
        return dict(row=dict(case_id=key, scenario_id=case["scenario_id"], seed=seed, level="L2",
                             target_range_km=p["range_km"], target_speed_mps=p["speed_mps"],
                             controller=dict(morph=True, policy_sha256=policy, teacher_sha256="c"*64),
                             failure_category=cat, hit=hit, failed=rejected, physical_violation=False,
                             G=float(hit), dD_km=0 if hit else 8, dV_mps=0,
                             min_margin=.1, n_switches=5, t_end=3 if rejected else 1200))
    return dict(p, case=case, teacher=flight(teacher, None, False) if split == "fit" else None,
                student=flight(student, actor, failed) if actor else None, split=split)


class TaskSpaceTests(unittest.TestCase):
    def test_bound_sources_overlap_and_no_historical_mastery(self):
        state = space.initialize()
        cells = state["cells"]
        self.assertEqual(len(cells), 168)
        self.assertEqual(space.locate(1950, 1100), "r00v00")
        self.assertEqual(space.locate(2550, 1800), "r11v13")
        self.assertIn(space.locate(2516.888, 1757.037), cells)
        with self.assertRaises(ValueError):
            space.locate(2550.1, 1600)
        self.assertEqual(sum(c["core"] for c in cells.values()), 7)
        self.assertEqual(sum(bool(c["prior"]) for c in cells.values()), 12)
        self.assertTrue(all(c["witnesses"] == c["teacher_n"] == c["student_n"] == 0 for c in cells.values()))
        priors = [p for c in cells.values() for p in c["prior"]]
        self.assertEqual(Counter(p["group"] for p in priors), dict(core=5, secondary=5, center17=4))
        self.assertEqual(sum(p["hits"] for p in priors if p["group"] == "core"), 36)
        self.assertIn(dict(keys=["l2d_fit_023", "l2d_fit_143"], fraction=.492), state["overlaps"])
        self.assertEqual(json.loads(json.dumps(state, allow_nan=False)), state)
        self.assertEqual(space.wilson(0, 0), [None, None])
        self.assertAlmostEqual(space.wilson(9, 10)[0], .59584997, places=6)

    def test_course_training_archive_if_local(self):
        archive = Path(__file__).resolve().parents[5] / "curriculum_ops/course17_20261223/output"
        if not (archive / "fit.tar").is_file():
            self.skipTest("historical training archive available only at local packaging time")
        self.assertEqual(space.verify_course(archive), space.COURSE)

    def test_full_synthetic_schedule_is_disjoint_and_resumable(self):
        state = space.initialize()
        sealed = space.independent()
        self.assertEqual(Counter(p["cell"] for p in sealed), dict.fromkeys(state["cells"], 4))
        used = {(p["range_km"], p["speed_mps"]) for p in sealed}
        self.assertEqual(len(used), 672)
        def claim(panel):
            for p in panel:
                xy = p["range_km"], p["speed_mps"]
                self.assertNotIn(xy, used)
                self.assertEqual(space.locate(*xy), p["cell"])
                used.add(xy)
        for g in range(13):
            original = json.dumps(state, sort_keys=True)
            fit = space.propose(state, g, 160, "fit")
            self.assertEqual(fit, space.propose(json.loads(original), g, 160, "fit"))
            self.assertEqual(Counter(p["source"] for p in fit), {"retain": 56, "learn": 56, "frontier": 24, "global": 24})
            if not g:
                self.assertEqual({p["anchor"] for p in fit if p["anchor"]},
                                 {p["key"] for c in state["cells"].values() for p in c["prior"]})
            hold = space.propose(state, g, 32, "hold")
            focus = [p["cell"] for p in fit]
            admit = space.propose(state, g, 192, "admit", focus=focus)
            self.assertTrue(set(focus) <= {p["cell"] for p in admit})
            self.assertEqual(len(hold), 32)
            self.assertEqual(len(admit), 192)
            for panel in (fit, hold, admit):
                claim(panel)
            # One new observed cell per round keeps the synthetic experiment active.
            fresh = next(p["cell"] for p in fit if not state["cells"][p["cell"]]["witnesses"])
            actor = A if g else None
            records = [record(p, g * 1000 + i, actor, teacher=p["cell"] == fresh) for i, p in enumerate(fit)]
            updated = space.advance(state, g, records, actor)
            self.assertEqual(original, json.dumps(state, sort_keys=True))
            state = updated
            self.assertEqual(state["stop"], g == 12)
            self.assertEqual(state["history"][-1]["new_discovered"], [fresh])
            self.assertEqual(state["history"][-1]["global_visited"], min(24 * (g + 1), 168))
        search = space.propose(state, 13, 4 * 24, "fit")
        claim(search)
        claim(space.propose(state, 13, 192, "admit", focus=[p["cell"] for p in search]))
        confirm = space.confirmation(state, 20)
        self.assertEqual(len(confirm), 13 * 20)
        claim(confirm)
        self.assertEqual(sealed, space.independent())

    def test_coverage_before_stopping_and_no_infeasibility_inference(self):
        state = space.initialize()
        for g in range(7):
            actor = A if g else None
            draws = space.propose(state, g, 160, "fit")
            records = [record(p, g * 1000 + j, actor) for j, p in enumerate(draws)]
            state = space.advance(state, g, records, actor)
            self.assertFalse(state["stop"])
            state = space.after_admission(state, A)
            self.assertEqual(state["stop"], g == 6)
        self.assertEqual(state["stagnant"], 6)
        self.assertTrue(all(c["global_n"] == 1 and c["status"] in ("UNKNOWN", "PROVISIONAL")
                            for c in state["cells"].values()))
        with self.assertRaises(ValueError):
            space.advance(state, 7, records, A)

    def test_mastery_by_policy_only_and_post_freeze_refresh(self):
        state = space.advance(space.initialize(), 0, [record(point(2451, 1701), 1, teacher=True)], None)
        cell = space.locate(2451, 1701)
        self.assertEqual(state["cells"][cell]["status"], "PROVISIONAL")
        records = [record(point(2452 + i, 1703), 10+i, A, teacher=i == 9, student=i < 9) for i in range(10)]
        state = space.advance(state, 1, records, A)
        c = state["cells"][cell]
        self.assertEqual((c["status"], c["teacher_only"], c["student_only"]), ("MASTERED", 1, 9))
        self.assertEqual((c["student_n"], c["student_hits"], c["witnesses"]), (10, 9, 11))
        self.assertTrue(all(p["cell"] == cell for p in space.propose(state, 2, 160, "fit") if p["source"] == "retain"))
        edges = space.propose(state, 2, 192, "admit", focus=[space.locate(2000, 1200)])
        self.assertIn(cell, {p["cell"] for p in edges})
        changed = space.advance(state, 2, [record(point(2464, 1705), 30, B, student=True)], B)
        self.assertEqual(changed["cells"][cell]["student_n"], 1)
        self.assertEqual(changed["cells"][cell]["status"], "LEARNABLE")
        confirm = [dict(record(p, 100+i, B, student=i < 18, split="refresh"), generation=13)
                   for i, p in enumerate(space.confirmation(changed, 20))]
        out = space.refresh(changed, confirm, B)
        f = out["cells"][cell]
        self.assertEqual(out["history"][-1]["generation"], 13)
        self.assertTrue(all(r["generation"] == 13 for r in f["refresh_evidence"]))
        self.assertEqual((f["student_n"], f["student_hits"], f["status"]), (20, 18, "MASTERED"))
        self.assertEqual(f["evidence"], changed["cells"][cell]["evidence"])
        self.assertEqual(f["witnesses"], changed["cells"][cell]["witnesses"])
        self.assertEqual(out["history"][-1]["new_discovered"], [])
        confirm[-1] = record(confirm[-1], 999, B, student=False, failed=True, split="refresh")
        rejected = space.refresh(changed, confirm, B)
        self.assertEqual(rejected["cells"][cell]["status"], "LEARNABLE")
        with self.assertRaises(ValueError):
            space.refresh(changed, confirm[:9], B)
        with self.assertRaises(ValueError):
            space.advance(out, 3, records, A)

    def test_independent_edges_and_conflicting_outcomes(self):
        origin = space.locate(2401, 1651)
        state = space.advance(space.initialize(), 0, [
            record(point(2401, 1651), 1, teacher=True), record(point(2403, 1651), 2, teacher=True)], None)
        def edges(s):
            return {d: w for k, o, d, w in space._fronts(s["cells"]) if o == origin}
        before = edges(state)
        self.assertEqual(set(before), set(space.DIRECTIONS))
        for g in (1, 2):
            bad = point(2351+g, 1651, "frontier", origin=origin, direction="short")
            good = point(2451+g, 1651, "frontier", origin=origin, direction="long")
            state = space.advance(state, g, [record(bad, 10*g, A), record(good, 10*g+1, A, teacher=True)], A)
        after = edges(state)
        self.assertLess(after["short"], before["short"])
        self.assertEqual(after["fast"], before["fast"])
        self.assertEqual(state["cells"][origin]["directions"]["short"]["dry_rounds"], 2)
        self.assertTrue(any(o == good["cell"] and d == "long" for _, o, d, _ in space._fronts(state["cells"])))
        self.assertEqual(state["cells"][bad["cell"]]["status"], "UNKNOWN")

    def test_reject_validation_leakage_duplicate_cases_and_actor_drift(self):
        state = space.initialize()
        rec = record(point(2200, 1401), 1)
        for split in ("admit", "hold", "final", "refresh"):
            wrong = deepcopy(rec)
            wrong["case"]["split"] = wrong["split"] = split
            with self.assertRaises(ValueError):
                space.advance(state, 0, [wrong], None)
        for wrong in (dict(rec, source="independent"), dict(rec, cell="bad"), dict(rec, source="admit")):
            with self.assertRaises(ValueError):
                space.advance(state, 0, [wrong], None)
        with self.assertRaises(ValueError):
            space.advance(state, 0, [rec, rec], None)
        state = space.advance(state, 0, [rec], None)
        for r in (record(point(2201, 1402), 2, B), record(point(2201, 1402), 1, A),
                  record(point(2200, 1401), 2, A)):
            with self.assertRaises(ValueError):
                space.advance(state, 1, [r], A)


if __name__ == "__main__":
    unittest.main()
