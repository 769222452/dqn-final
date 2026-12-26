"""No simulator calls. Run in the paired OPEN / center profile, once per arm."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from unittest import TestCase, skipUnless
import os
import tempfile

from .arm import PAIRED

ACTIVE = (PAIRED and os.environ.get("ADAPTIVE17_PROFILE") == "center"
          and os.environ.get("ADAPTIVE17_OPEN") == "1")
if ACTIVE:
    from . import paired_center as p
    from .test_learn import visit, label
    from .test_runner import record


def _tiny_visit(i, split, parent, g):
    example = visit(i, split=split, parent=parent, generation=g)
    if p.FIXED:
        for sample in (example["teacher"], example["student"]):
            if sample is None:
                continue
            row = sample["row"]
            row["n_switches"] = 0
            row["controller"].update(morph=False, geometry=p.c.LOCK)
            previous = p.pc.U0.tolist()
            for j, (t, plan) in enumerate(sample["plans"]):
                raw = sample["labels"][j][1][:3] + [0.0]*3
                plan[3:] = [0.0]*3
                status = "FEASIBLE_HOLD" if previous == raw else "ACCEPTED_IMPROVEMENT"
                sample["labels"][j] = label(t,(row["target_range_km"],row["target_speed_mps"]),
                                             previous,raw,status)
                previous = plan
    return example


@skipUnless(ACTIVE, "paired OPEN center only")
class PairedCenterTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels, cls.registry = p._cohorts()

    def test_pinned_targets_and_fields(self):
        self.assertEqual(len(self.registry), 9216)
        self.assertEqual(p.BUDGET, 8640)
        self.assertEqual([len(x[split]) for x in self.panels for split in p.QUOTA],
                         [160,32,192]*12)
        # Pin seed/coordinate tuples only. Runtime-specific full field hashes are
        # sealed independently in the experiment identity and are compared by arm.
        self.assertEqual(p.digest([p.t.indexes(x[s]) for x in self.panels for s in p.QUOTA]),
                         "196b347b7e2522e369789efd4b9743740c74e46884d58e54016b395e40cdd4f2")
        with self.assertRaises(ValueError):
            p.t.claim(self.panels[0]["hold"], set(self.registry))

    def test_paired_gate_and_previous_candidate(self):
        points = self.panels[1]["admit"]
        rows = {role:[dict(row=record(x)) for x in points] for role in ("parent", "candidate")}
        gate = p.paired(points, rows, 1)
        self.assertFalse(gate["accepted"])
        self.assertEqual(p.update("incumbent", "rejected", gate), ("rejected", "incumbent"))
        rows["parent"][0] = dict(row=record(points[0], hit=False))
        self.assertTrue(p.paired(points, rows, 1)["accepted"])
        rows["candidate"] = rows["candidate"][::-1]
        with self.assertRaises(ValueError):
            p.paired(points, rows, 1)

    def test_carry_retained_weights_not_rejected_weights(self):
        # Real two-head optimizer and warm starts, four synthetic visits per
        # generation and a few update steps for this unit test only.
        spec = deepcopy(p.learn.SPEC)
        spec["bc"]["steps"] = spec["dagger"]["steps"] = 2
        spec["optimizer"].update(batch=16, eval_every=1)
        parent = None
        trajectory = []
        with patch.object(p.learn, "SPEC", spec), patch.object(
                p.ca, "fly", side_effect=AssertionError("unexpected simulation")):
            for g in range(p.LAST+1):
                trajectory.extend(_tiny_visit(g*4+i, "hold" if i==3 else "fit", parent, g)
                                  for i in range(4))
                fitted, diag = p.learn.fit(trajectory, parent, g, "a"*64)
                if not g:
                    retained = fitted
                else:
                    for head in p.learn.HEADS:
                        self.assertEqual(diag[head]["initialized_from"],
                                         p.digest(parent[head+"_head"]))
                parent = fitted
            self.assertIs(p._handoff(parent, parent), parent)
            result = p._handoff(parent, retained)
            self.assertEqual(result["collector_weights_from"], retained["sha256"])
            self.assertNotEqual(result["sha256"], parent["sha256"])
            self.assertEqual(result["fit_identity"], parent["fit_identity"])
            for head in p.learn.HEADS:
                self.assertEqual(result[head+"_head"], retained[head+"_head"])
            self.assertEqual(12, len(result["fit_identity"]["plan_data"]))
            p.learn.check_arm(result)
            # The next collector is the retained policy wrapped in the G11
            # evidence ledger. Even its first student visit must use that SHA.
            next_rows = trajectory + [_tiny_visit(48, "fit", result, 12)]
            prepared = p.learn._prepare(next_rows, result, 12)
            self.assertEqual(prepared[3][:-1], result["fit_identity"]["plan_data"])
            self.assertEqual(prepared[-1]["collectors"]["12"], result["sha256"])
            with self.assertRaises(ValueError):
                p.learn._prepare(next_rows, parent, 12)
            with self.assertRaises(ValueError):
                p._handoff(retained, parent)

    def test_completion_detects_changes_across_arms_and_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            info = dict(id="b"*64,panel_sha="c"*64)
            p.t.save(root/"identity.json",info)
            p.t.save(root/"panels.json",[])
            frozen = dict(experiment=info["id"],arm=p.ARM,start="d"*64,
                          flights=p.BUDGET,panel_sha=info["panel_sha"])
            p.t.save(root/"frozen.json",frozen)
            receipt = dict(frozen,files=p.hashes(root))
            p.t.save(root/"complete.json",receipt)
            self.assertEqual(p._completion(root,info,verify_files=True)["start"],frozen["start"])
            with patch.object(p,"ARM","morph" if p.FIXED else "fixed"):
                with self.assertRaises(ValueError):
                    p._completion(root,info,verify_files=True)
            (root/"panels.json").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                p._completion(root,info,verify_files=False)
