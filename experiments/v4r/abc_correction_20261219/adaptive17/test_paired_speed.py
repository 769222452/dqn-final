"""Regression tests for the opt-in paired kernels and replay executor."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from . import fast_aero as aero, parallel_verify as verify, paired_probe as probe


class BuildIdentity(unittest.TestCase):
    def test_explicit_modes_only(self):
        with patch.dict(os.environ, ADAPTIVE17_AERO="unsealed"):
            with self.assertRaises(ValueError):
                aero.identity()
        with patch.dict(os.environ, ADAPTIVE17_AERO="reference"):
            spec = aero.identity()
            self.assertNotIn("build", spec)
            fake = SimpleNamespace(db=SimpleNamespace(), reachability=None)
            self.assertIsNone(aero.install(fake, morph=True, expected=spec))
            with self.assertRaises(ValueError):
                aero.install(fake, morph=True, expected={"mode": "native"})

    def test_missing_and_tampered_build_refused(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, ADAPTIVE17_KERNEL_DIR=tmp, ADAPTIVE17_AERO="native"):
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                aero.identity()
            lib = folder / aero.LIBRARY
            lib.write_bytes(b"not loaded by this test")
            good = dict(aero._platform(), compiler="unit-test", sha256=aero._sha(lib))
            receipt = folder / "build.json"
            def put(payload):
                receipt.write_text(json.dumps(payload), encoding="utf8")
            put(good)
            self.assertEqual(aero.identity()["build"], good)
            for k in ("source_sha256", "flags", "library", "compiler", "sha256", "abi", "numpy", "scipy"):
                put(dict(good, **{k: None}))
                with self.assertRaises(ValueError):
                    aero.build(folder)
            put(good)
            lib.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                aero.identity()

    def test_compare_checks_raw_bytes(self):
        a = np.array([0.])
        for other in (-a, a.astype(np.float32), a.reshape(1, 1)):
            with self.assertRaises(RuntimeError):
                aero._compare("test", (a,), (other,))
        with self.assertRaises(RuntimeError):
            aero._compare("test", (a,), (a, a))

    def test_mismatch_is_sticky_even_if_caught_by_flight_code(self):
        worker = object.__new__(aero.FullLibrary)
        worker.mismatch = None
        with self.assertRaises(RuntimeError):
            worker._match("inverse", lambda: (np.array([0.]),), (), (np.array([1.]),))
        with self.assertRaisesRegex(RuntimeError, "comparison failed"):
            worker.assert_clean()

    def test_probe_excludes_only_timers(self):
        row = dict(seconds=3., sha256="raw", outcome="COMPLETED_HIT", hit=True, index=3)
        ref = dict(arm="morph", model="a", role="student", input_sha256="t",
                   backend=dict(mode="reference"), results=[row])
        new = deepcopy(ref)
        new["backend"] = dict(mode="native", build={"sha256": "b"})
        new["results"][0]["seconds"] = 1.
        self.assertEqual(probe.compare([ref, new]), 1)
        with self.assertRaises(ValueError):
            probe.compare([ref, dict(new, model="b")])
        with self.assertRaises(ValueError):
            probe.compare([ref, dict(new, results=[dict(row, sha256="changed")])])
        self.assertEqual(probe.remove_timers(dict(a=[dict(wall_s=1, time_s=2)])), dict(a=[dict(time_s=2)]))


class Inventory(unittest.TestCase):
    def test_blocks_must_partition_the_original_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            jobs = dict(a=1, b=2)
            def parts(sequence):
                names = []
                for i, key in enumerate(sequence):
                    name = f"block{i:05d}_mock.zip"
                    with zipfile.ZipFile(root / name, "w") as z:
                        z.writestr(key, key)
                    names.append(name)
                return list(verify._tasks(root, names, "id", jobs, True, False))
            self.assertEqual([t[3] for t in parts("ba")], [dict(b=2), dict(a=1)])
            for seq in ("a", "aac", "ac", "abbb", ""):
                with self.assertRaises(ValueError):
                    parts(seq)
            with self.assertRaises(ValueError):
                list(verify._tasks(root, ["block00001_mock.zip"], "id", jobs, True, False))

    def test_workers_within_allocation(self):
        for raw in ("0", "-1", "9", "x", "02", "3"):
            with patch.dict(os.environ, ADAPTIVE17_VERIFY_WORKERS=raw, SLURM_CPUS_PER_TASK="2"):
                with self.assertRaises(ValueError):
                    verify.worker_count()

    def test_one_pool_and_cleanup_on_failure(self):
        with patch.object(verify, "worker_count", return_value=3), patch.object(
                verify, "ProcessPoolExecutor") as executor:
            with self.assertRaisesRegex(RuntimeError, "abort"):
                with verify.verification(), verify.verification():
                    self.assertIsNotNone(verify._POOL)
                    raise RuntimeError("abort")
            executor.assert_called_once()
            self.assertIsNone(verify._POOL)


@unittest.skipUnless(os.environ.get("LABEL_SRC") and os.environ.get("ADAPTIVE17_ARM") in ("morph", "fixed"),
                     "requires paired runtime")
class SealedReplay(unittest.TestCase):
    def test_sibling_receipt_and_no_seal_on_damage(self):
        from . import contract as t, run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study_open"
            root.mkdir()
            payload = root / "block.bin"
            payload.write_bytes(b"checked")
            receipt = dict(experiment="d", flights=7, files=run.hashes(root))
            t.save(root / "complete.json", receipt)
            proof = verify.record_verified(root, "morph", "d", 7, receipt)
            self.assertEqual(proof.parent, root.parent)
            self.assertEqual(t.c.read(proof)["completion_sha256"], t.file_sha256(root / "complete.json"))
            self.assertEqual(receipt["files"], run.hashes(root))
            payload.write_bytes(b"changed")
            with self.assertRaisesRegex(Exception, "changed during replay"):
                verify.record_verified(root, "morph", "d", 7, receipt)


@unittest.skipUnless(os.environ.get("ADAPTIVE17_KERNEL_DIR") and os.environ.get("LABEL_SRC")
                     and os.environ.get("ADAPTIVE17_AERO") in ("checked", "native"),
                     "set the paired kernel directory and checked/native mode for real table tests")
class RealTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from certified_flight.aero import AeroDatabase
        from certified_flight.reachability import CLReachability
        root = Path(os.environ["LABEL_SRC"])
        db = AeroDatabase(root / "data/geometry_f8d2000b", candidate_mode="all")
        cls.db = db
        cls.reach = CLReachability(SimpleNamespace(db=db, mission=None))
        spec = aero.identity()
        cls.engine = aero.FullLibrary(db, cls.reach, spec)
        cls.engine.shadow = True

    def test_inverse_and_envelope_match_grid_and_off_grid(self):
        db, worker = self.db, self.engine
        M, A = db.M, db.A
        rng = np.random.default_rng(20261228)
        count = worker.inverse_calls
        # Exact feasibility boundaries, out-of-span demands and off-grid cases.
        pairs = [(m, db.curves(m)[0, j, 0]) for m in M for j in (0, -1)]
        pairs += [(M[0], -10.), (M[-1], 10.)]
        pairs += [(rng.uniform(M[0], M[-1]), rng.uniform(0., 0.6)) for _ in range(20)]
        for m, lift in pairs:
            self.assertEqual(len(worker.query(m, lift)[0]), 2091)
        self.assertEqual(worker.inverse_calls-count, len(pairs))
        boxes = [(M[0], M[-1], A[0], A[-1]), (M[1], M[1], A[1], A[1])]
        for _ in range(25):
            boxes.append((*sorted(rng.uniform(M[0], M[-1], 2)), *sorted(rng.uniform(A[0], A[-1], 2))))
        count = worker.full_boxes
        for box in boxes:
            self.assertEqual(len(worker.bounds(*box, list(range(2091)))[0]), 2091)
        self.assertEqual(worker.full_boxes-count, len(boxes))

    def test_fixed_and_partial_cases_are_reference_only(self):
        db, w = self.db, self.engine
        sim = SimpleNamespace(db=db, reachability=self.reach)
        self.assertIsNone(aero.install(sim, morph=False, expected=aero.identity()))
        self.assertNotIn("_equal_lift", vars(db))
        args = (db.M[0], db.M[-1], db.A[0], db.A[-1], [1262, 2])
        aero._compare("partial", w.reference_box(*args), w.bounds(*args))
        with patch.object(db, "candidates", np.asarray([1262, 2])):
            count = w.inverse_calls
            out = w.query(db.M[0], 0.1)
            self.assertEqual(w.inverse_calls, count)
            aero._compare("subset", w.reference_query(db.M[0], 0.1), out)
            # The original masked query keeps row identities across the entire library.
            self.assertEqual(out[0].shape, (2091,))
            outside = np.ones(2091, dtype=bool)
            outside[db.candidates] = False
            self.assertTrue(np.isnan(out[0][outside]).all())
            self.assertTrue(np.isinf(out[1][outside]).all())
            self.assertFalse(out[2][outside].any())
        with self.assertRaises(ValueError):
            w.query(db.M[0], float("nan"))
        for func in (w.reference_query, w.query):
            with self.assertRaisesRegex(Exception, "Mach"):
                func(db.M[-1] + 1, 0.1)


if __name__ == "__main__":
    unittest.main()
