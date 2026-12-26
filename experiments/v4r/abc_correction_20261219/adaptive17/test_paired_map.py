"""Isolated parser, panel, resume and denominator checks. No flight dispatch."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import paired_map as m


def mock_row(p):
    case = p["case"]
    return dict(case_id=case["case_id"], scenario_id=case["scenario_id"], level="L2",
                seed=case["scenario"]["seed"], target=case["target"]["name"],
                target_range_km=p["range_km"], target_speed_mps=p["speed_mps"],
                hit=False, G=-0.5, failed=False, physical_violation=False,
                failure_category="COMPLETED_MISS", reason="END", t_end=1200,
                range_km=p["range_km"]-7., V_end=p["speed_mps"], dD_km=-7., dV_mps=0.,
                n_switches=0, min_margin=0.1, wall_s=1.0,
                controller=dict(morph=m.MORPH, cycles=1))


def stub(p, key, info):
    return dict(key=key, case=m.digest(p["case"]), policy=info["policy"], arm=m.ARM,
                row=mock_row(p), trajectory_sha256="b"*64, start=1262, plans=[[0, [0.]*6]])


class Design(unittest.TestCase):
    def test_common_grid(self):
        d = m.design()
        self.assertEqual(len(d["tiles"]), 650)
        self.assertEqual(d["flight_count"], 65000)
        self.assertEqual(m.grid.bounds(m.TILES[0]), [2075., 2087.5, 1175., 1200.])
        self.assertEqual(m.grid.bounds(m.TILES[-1]), [2387.5, 2400., 1775., 1800.])
        initial = m.sample(d, 0)
        self.assertEqual({v["tile"] for v in initial}, set(m.TILES))
        with patch.object(m, "ARM", "fixed"):
            self.assertEqual(initial, m.sample(d, 0))
        with patch.object(m, "ARM", "morph"):
            self.assertEqual(initial, m.sample(d, 0))
        seen = set()
        m.t.claim(initial+m.sample(d, 99)+m.sample(m.design(1), 0)
                  +m.sample(m.design(smoke_cases=4), 0), seen)
        self.assertEqual(len(seen), (650*3+4)*2)

    def test_heldout_and_batches(self):
        d = m.design(layers=6)
        packets = list(m.batches(d))
        self.assertEqual([len(pts) for _, pts in packets], [3250, 650])
        self.assertEqual(m.inventory(d, set()), {k: m.digest(pts) for k, pts in packets})
        for v in m.t.indexes(packets[0][1][:1])[0]:
            with self.assertRaises(ValueError):
                m.inventory(d, {v})
        for values in ((0, 0), (101, 0), (1, -1), (1, 651), (True, 0)):
            with self.assertRaises(ValueError):
                m.design(*values)

    def test_denominator_and_wilson(self):
        spec = m.design(smoke_cases=4)
        rows = [dict(mock_row(p), tile=p["tile"]) for p in m.sample(spec, 0)]
        rows[0].update(failed=True, physical_violation=True,
                       failure_category="PHYSICAL_CONSTRAINT_VIOLATION")
        rows[1].update(failed=True, failure_category="CERTIFICATION_REJECTED")
        tiles = m.summarize(rows, spec, [rows[0]["tile"]])
        self.assertEqual(sum(t["failed"] for t in tiles), 2)
        self.assertEqual(sum(t["physical"] for t in tiles), 1)
        self.assertEqual(sum(t["trained"] for t in tiles), 1)
        self.assertEqual(sum(t["n"] for t in tiles), 4)
        self.assertAlmostEqual(m.intervals(0, 100)[1], .0369935, 6)
        self.assertEqual(m.intervals(100, 100)[1], 1)
        for bad in (rows[:-1], rows[:-1]+rows[:1],
                    rows[:-1]+[dict(rows[-1], target_range_km=1.)],
                    rows[:-1]+[dict(rows[-1], G=float("nan"))],
                    rows[:-1]+[dict(rows[-1], hit=True)]):
            with self.assertRaises(ValueError):
                m.summarize(bad, spec, [])

    def test_wrong_arm_and_policy(self):
        p = m.sample(m.design(smoke_cases=1), 0)[0]
        info = dict(policy="c"*64, arm=m.ARM)
        good = stub(p, "key", info)
        for field, value in (("arm", "other"), ("policy", "d"*64), ("case", "f"*64),
                             ("key", "wrong"), ("trajectory_sha256", "missing")):
            with self.assertRaises(ValueError):
                m.validate(dict(good, **{field: value}), p, "key", info, ())
        bad = deepcopy(good)
        bad["row"]["controller"]["morph"] = not m.MORPH
        with self.assertRaises(ValueError):
            m.validate(bad, p, "key", info, ())


class Resume(unittest.TestCase):
    def test_compressed_replay(self):
        spec = m.design(smoke_cases=4)
        tag, points = next(m.batches(spec))
        info = dict(id="abc", policy="c"*64, arm=m.ARM, manifests=m.inventory(spec, set()))
        by_id = {p["case"]["case_id"]: p for p in points}
        seen = []

        def worker(case, h, key):
            seen.append(case["case_id"])
            return stub(by_id[case["case_id"]], key, info)

        with TemporaryDirectory() as tmp, patch.object(m, "ROOT", Path(tmp)), \
                patch.object(m, "work", worker), patch.object(m.evidence, "_row") as audit, \
                ThreadPoolExecutor(2) as pool:
            expected = m.packet(info, tag, points, (), pool, 2)
            self.assertEqual(len(seen), 4)
            self.assertEqual(audit.call_count, 4)
            self.assertEqual(expected, m.packet(info, tag, points, (), None, 2))
            self.assertEqual(expected, m.packet(info, tag, points, (), pool, 2))
            self.assertEqual(len(seen), 4)
            folder = Path(tmp)/"packets"/tag
            block = next(folder.glob("block*"))
            raw = block.read_bytes()
            block.write_bytes(raw[:-1])
            with self.assertRaises(ValueError):
                m.packet(info, tag, points, (), pool, 2)
            block.write_bytes(raw)
            with self.assertRaises(ValueError):
                m.packet(dict(info, policy="a"*64), tag, points, (), None, 2)
            block.unlink()
            with self.assertRaises(ValueError):
                m.packet(info, tag, points, (), pool, 2)
            self.assertEqual(len(seen), 4)

    def test_partial_packet(self):
        spec = m.design(smoke_cases=3)
        tag, points = next(m.batches(spec))
        info = dict(id="abc", policy="d"*64, arm=m.ARM, manifests=m.inventory(spec, set()))
        attempts = []
        by_id = {p["case"]["case_id"]: p for p in points}

        def worker(case, h, key):
            attempts.append(case["case_id"])
            return stub(by_id[case["case_id"]], key, info)

        with TemporaryDirectory() as tmp, patch.object(m, "ROOT", Path(tmp)), \
                patch.object(m, "work", worker), patch.object(m.evidence, "_row"), \
                ThreadPoolExecutor(1) as pool:
            key = m.digest(dict(experiment=info["id"], tag=tag, points=points, policy=info["policy"]))
            m._append(Path(tmp)/"packets"/tag, [], [stub(points[0], key, info)])
            rows = m.packet(info, tag, points, (), pool, 1)
            self.assertEqual(len(rows), 3)
            self.assertEqual(attempts, [p["case"]["case_id"] for p in points[1:]])
            self.assertEqual(rows, m.packet(info, tag, points, (), None, 1))


if __name__ == "__main__":
    unittest.main()
