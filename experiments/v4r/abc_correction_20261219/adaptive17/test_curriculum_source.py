"""Read-only import and one authorized cross-experiment training boundary."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from . import curriculum_source as cs, learn, space
from .test_learn import EXPERIMENT, history, visit

NEW = "b"*64


@skipUnless(space.CENTER_ONLY, "requires ADAPTIVE17_PROFILE=center")
class CenterImport(TestCase):
    def test_only_pinned_center_can_start_g12(self):
        spec = deepcopy(learn.SPEC)
        spec["bc"]["steps"] = spec["dagger"]["steps"] = 4
        spec["optimizer"].update(eval_every=2, batch=16)
        with patch.object(learn, "SPEC", spec):
            data = history()
            bc = learn.fit(data, None, 0, EXPERIMENT)[0]
            for g in range(1, 12):
                data.extend((visit(6+2*g, parent=bc, generation=g),
                             visit(7+2*g, "hold", parent=bc, generation=g)))
            g11 = learn.fit(data, bc, 11, EXPERIMENT)[0]
            data.extend((visit(30, parent=g11, generation=12),
                         visit(31, "hold", parent=g11, generation=12)))
            token = (EXPERIMENT, g11["sha256"])
            with self.assertRaisesRegex(ValueError, "invalid center import"):
                learn.fit(data, g11, 12, NEW, import_center=token)
            with patch.object(cs, "SEQ_ID", EXPERIMENT), patch.object(cs, "MODEL", g11["sha256"]):
                for opts in ({}, {"import_center": (EXPERIMENT, bc["sha256"])},
                             {"import_center": token, "import_first": token},
                             {"import_center": token, "balanced": True}):
                    with self.assertRaises(ValueError):
                        learn.fit(data, g11, 12, NEW, **opts)
                for gen, dest in ((12, EXPERIMENT), (13, NEW)):
                    with self.assertRaisesRegex(ValueError, "invalid center import"):
                        learn.fit(data, g11, gen, dest, import_center=token)
                drift = deepcopy(data)
                drift[0]["cell"] = "relabeled"
                with self.assertRaisesRegex(ValueError, "training history changed"):
                    learn.fit(drift, g11, 12, NEW, import_center=token)
                child, diag = learn.fit(data, g11, 12, NEW, import_center=token)
                meta = child["fit_identity"]
                self.assertEqual(meta["experiment"], NEW)
                self.assertEqual(meta["imported_experiment"], EXPERIMENT)
                self.assertEqual(meta["parent"], g11["sha256"])
                self.assertEqual(meta["plan_data"][:-1], g11["fit_identity"]["plan_data"])
                self.assertEqual(meta["scaler_sha256"], g11["fit_identity"]["scaler_sha256"])
                self.assertEqual(diag["collectors"]["12"], g11["sha256"])
                data.extend((visit(32, parent=child, generation=13),
                             visit(33, "hold", parent=child, generation=13)))
                later = learn.fit(data, child, 13, NEW)[0]
                self.assertEqual(later["fit_identity"]["parent"], child["sha256"])

    def test_use_previous_candidate_for_collection(self):
        models = [dict(sha256=str(g)) for g in range(12)]
        parts = [dict(fit=[dict(generation=g)], hold=[]) for g in range(12)]

        def source(root, part, g, bc):
            self.assertEqual(bc, models[0])
            out = dict(teacher=[g])
            if g == 1:
                out["student"] = [bc]
            return out

        def archived(root, tag, experiment, points, actors, collect):
            g = points[0]["generation"]
            self.assertTrue(2 <= g <= 11 and collect)
            self.assertEqual((experiment, tag), (cs.SEQ_ID, f"g{g:02d}_collect"))
            self.assertEqual(actors, {"student": models[g-1]})
            return {"student": [actors["student"]]}

        with patch.object(cs.sd, "collection", side_effect=source), patch.object(cs.sd, "archive", side_effect=archived):
            rows = cs._visits(None, None, models, parts)
        self.assertEqual([x["teacher"] for x in rows], list(range(12)))
        self.assertEqual([x["student"] for x in rows], [None]+models[:-1])

    def test_signed_manifest_and_selection(self):
        with TemporaryDirectory() as root:
            path = Path(root).resolve()
            cs.t.save(path/"selected.json", {"applied": cs.MODEL})
            cs.t.save(path/"complete.json", dict(experiment=cs.SEQ_ID, job="39792102", flights=cs.sd.BUDGET,
                      files={"selected.json": cs.file_sha256(path/"selected.json")}))
            with self.assertRaisesRegex(ValueError, "completion receipt"):
                cs._reader(path)
            with patch.object(cs, "COMPLETE", cs.file_sha256(path/"complete.json")):
                read = cs._reader(path)
                self.assertEqual(read("selected.json")["applied"], cs.MODEL)
                (path/"selected.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "changed center file"):
                    read("selected.json")

    def test_preflight_never_fits_or_reads_labels(self):
        root = Path(__file__).resolve().parent
        models = list(range(12))
        with patch.object(cs, "_manifest", return_value=(models, None, None)), \
             patch.object(cs, "_visits", side_effect=AssertionError("read labels")), \
             patch.object(learn, "fit", side_effect=AssertionError("fit")):
            self.assertEqual(cs.preflight(root, root), 11)
