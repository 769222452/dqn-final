"""Synthetic timing tables only. Never launch flights or read old panels."""
import json
import unittest

from . import refine_timing as timing
from early17 import learning

FIT = timing.FIT
WIN = dict(hit=True, G=1., dd=0., dv=0.)
FAIL = dict(hit=False, failed=True, G=-4., dd=None, dv=None)


def panel():
    data = {name: {} for name in timing.NAMES}
    traces = {}
    for k in FIT:
        distance, speed = 2230.+(k-FIT.start)/10., 1410.
        for rows in data.values():
            rows[k] = dict(case_id=f"pair_{k}", seed=k, hit=False, failed=False,
                           target_range_km=distance, target_speed_mps=speed,
                           physical=False, G=-.5, dd=10., dv=0.)
        prev = timing.c.pc.U0.tolist()
        trace = []
        for t in range(0, 1200, 48):
            obs = [0.]*30
            obs[3], obs[18] = t/1200., 1.
            obs[11:13] = [distance/1000., speed/1000.]
            obs[19+int(t >= 400)+int(t >= 800)] = 1.
            obs[-6:] = prev
            prev = [.7, .7, .7, .2, .2, .2]
            trace.append([t, obs, prev])
        traces[k] = trace
    return data, traces


class TimingTests(unittest.TestCase):
    def test_wait_for_higher_return_and_refit(self):
        self.assertEqual(timing.TIMES, [0, 48, 96, 192, 384, 528, 912])
        self.assertEqual((len(timing.ACTIONS), len(timing.SETTINGS)), (22, 12))
        self.assertEqual(FIT, range(49200000, 49200120))
        data, traces = panel()
        for k in FIT:
            data["a00"][k].update(G=-.2)
            data["a21"][k].update(WIN)
        rule, selection = timing.fit(data, traces)
        self.assertEqual(selection["fit"], list(FIT))
        self.assertEqual((selection["constant"], selection["chosen"]), ("a21", 0))
        self.assertEqual(selection["train"], selection["fixed"]["a21"])
        self.assertEqual(selection["train"]["rescued"], 120)
        self.assertEqual(len(rule["heads"]["912"]["pool"]), 120)
        self.assertEqual(set(rule["heads"]), set(map(str, timing.TIMES)))
        for score, setting in zip(selection["cv"], timing.SETTINGS, strict=True):
            self.assertEqual(setting, score["setting"])
            self.assertEqual(score["picked"], ["a21" if setting["wait"] else "a00"]*120)
        loaded = json.loads(json.dumps([rule, selection], allow_nan=False))
        self.assertEqual(loaded, [rule, selection])
        trace = traces[FIT[0]]
        self.assertEqual(learning.predict(loaded[0], trace), "a21")
        trace[912//48][1][18] = 0.
        self.assertEqual(learning.predict(rule, trace), "base")

    def test_failed_baselines_and_invalid_clocks_stay_in_denominator(self):
        data, traces = panel()
        for k in FIT:
            data["a06"][k].update(WIN)
        data["base"][FIT[0]].update(FAIL)
        traces[FIT[0]] = traces[FIT[0]][:1]
        traces[FIT[1]][1][1][17] = 1.
        traces[FIT[2]][1][1][18] = 0.
        rule, selection = timing.fit(data, traces)
        self.assertEqual(len(rule["heads"]["48"]["pool"]), 117)
        self.assertEqual(selection["train"]["picked"], ["base"]*3+["a06"]*117)
        self.assertEqual(selection["train"]["fail"], [FIT[0]])
        self.assertEqual(selection["train"]["G"], (117-1-4)/120)

    def test_no_safe_selector_uses_base_and_preserves_oof_evidence(self):
        data, traces = panel()
        for k in FIT:
            data["a00"][k].update(WIN)
        bad = FIT[7]
        data["a00"][bad].update(FAIL, physical=True)
        rule, selection = timing.fit(data, traces)
        self.assertEqual(rule, {"mode": "base"})
        self.assertIsNone(selection["chosen"])
        self.assertEqual(selection["fallback"], "NO_SAFE_OOF_SELECTOR")
        self.assertEqual(selection["constant"], "base")
        self.assertEqual(selection["train"], selection["fixed"]["base"])
        self.assertEqual(learning.predict(rule, traces[bad]), "base")
        # The unsafe window is visible only when its failing field is held out.
        for score in selection["cv"]:
            self.assertEqual(score["picked"], ["a00" if k % 5 == bad % 5 else "base" for k in FIT])
            self.assertEqual(score["fail"], [bad])
            self.assertEqual(score["violations"], [bad])

    def test_no_training_support_keeps_all_failures_and_breaks_ties_by_order(self):
        data, traces = panel()
        for k in FIT:
            traces[k] = traces[k][:1]
            for rows in data.values():
                rows[k].update(FAIL)
        rule, selection = timing.fit(data, traces)
        self.assertTrue(all(head == {"names": []} for head in rule["heads"].values()))
        self.assertEqual((selection["constant"], selection["chosen"]), ("base", 0))
        self.assertEqual(selection["train"]["fail"], list(FIT))
        self.assertEqual(selection["train"]["picked"], ["base"]*120)

    def test_coverage_case_pairing_and_invalid_terminals(self):
        k = FIT[0]
        for change in (dict(seed=k+1), dict(seed=float(k)), dict(case_id="foreign"),
                       dict(target_range_km=2220.), dict(target_speed_mps=None),
                       dict(hit=1), dict(failed=0), dict(physical=None), dict(hit=True, failed=True),
                       dict(G=float("nan")), dict(G=True), dict(dd=None), dict(dv=float("inf"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                data, traces = panel()
                data["a02"][k].update(change)
                timing.fit(data, traces)
        for change in (
            lambda d, t: d.pop("a21"),
            lambda d, t: d["a20"].pop(k),
            lambda d, t: d["a20"][k].pop("dd"),
            lambda d, t: d["base"][k].update(case_id=d["base"][k+1]["case_id"]),
            lambda d, t: d["a00"].update({FIT.stop: d["a00"].pop(k)}),
            lambda d, t: t.update({float(k): t.pop(k)}),
            lambda d, t: t.update({FIT.start-1: t.pop(k)}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                data, traces = panel()
                change(data, traces)
                timing.fit(data, traces)

    def test_reject_swapped_traces(self):
        data, traces = panel()
        a, b = FIT[:2]
        traces[a], traces[b] = traces[b], traces[a]
        with self.assertRaisesRegex(ValueError, "trace target mismatch"):
            timing.fit(data, traces)

    def test_validate_whole_trace_even_outside_intervention_times(self):
        changes = [
            ((3, 0), 0.), ((3, 1, 3), 0.), ((3, 1, 11), 0.), ((3, 1, -1), 1.),
            ((3, 1, 18), 2.), ((3, 1, 0), float("nan")), ((3, 2, 0), float("inf")),
            ((0, 2, 0), 1.), ((3, 2, 0), .4), ((3, 2), [.5]*5), ((3,), []),
        ]
        for path, value in changes:
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                data, traces = panel()
                field = traces[FIT[0]]
                for i in path[:-1]:
                    field = field[i]
                field[path[-1]] = value
                timing.fit(data, traces)
        data, traces = panel()
        traces[FIT[0]].pop()
        with self.assertRaisesRegex(ValueError, "truncated"):
            timing.fit(data, traces)

    def test_legacy_fit_scope_remains_separate(self):
        data, traces = panel()
        args = data, traces, FIT[:2], timing.SETTINGS[0]
        with self.assertRaisesRegex(ValueError, "fit scope"):
            learning.fit_model(*args)
        with self.assertRaisesRegex(ValueError, "fit scope"):
            learning.fit_model(*args, panel="unknown")
        old = learning.FIT_FIELDS["early17"][:2]
        with self.assertRaisesRegex(ValueError, "fit scope"):
            learning.fit_model(data, traces, old, timing.SETTINGS[0], panel="adaptive17")
        # Reuse two synthetic examples without reading any historical results.
        original = {name: {k: rows[src] for k, src in zip(old, FIT)} for name, rows in data.items()}
        x = {k: traces[src] for k, src in zip(old, FIT)}
        self.assertEqual(learning.fit_model(original, x, old, timing.SETTINGS[0])["mode"], "learned")


if __name__ == "__main__":
    unittest.main()
