"""Synthetic checks for first-departure and per-state attribution."""
from unittest import TestCase
from unittest.mock import patch
from . import threshold as m


class SegmentTest(TestCase):
    def test_exact_endpoint_and_invalid_values(self):
        b = [1.]*6
        a = [1.e-21]*6
        self.assertEqual(m.point(b, a, 1).tolist(), a)
        self.assertEqual(m.point(b, [0.]*6, 512).tolist(), [511/512]*6)
        for invalid in ([1], [float("nan")]*6):
            with self.assertRaises(ValueError):
                m.point(b, invalid, 2)

    def test_state_counts_require_a_changed_rescuing_trial(self):
        def row(k, t, rescued, changed):
            return dict(case=k, index=1, trial=t, denominator=2,
                        rescued_at_endpoint=rescued, changed_48s=changed)
        r = [row("x", 0, True, True), row("x", 1, True, True),
             row("y", 0, True, False), row("y", 1, False, True)]
        self.assertEqual(m.counts(r), dict(all_trials=4, all_states=2,
                         all_changed_trials=3, all_changed_states=2,
                         rescued_trials=3, rescued_states=2,
                         rescued_changed_trials=2, rescued_changed_states=1))
        with self.assertRaises(ValueError):
            m.counts(r+r[:1])

    def test_first_difference_and_endpoint_check(self):
        s = dict(index=1, case=dict(split="fit",case_id="k"),
                 decision=dict(t=48, base=[0.]*6,action=[0.]*6),
                 trials=[dict(full=True, case_id="k", trial=0, action6=[1.]*6,
                              action=[2,60],hit=[False,True])])
        codes = {(0,n):[1,2,3,1] if n==1 else [1]*4 for n in m.DEN}
        codes["base"] = [1]*4
        with patch.object(m.d, "replay", return_value=codes):
            result = m.rows_for(1, s, None, None)
            self.assertEqual([x["first_request_offset_s"] for x in result], [None]*6+[12])
            s["trials"][0]["action"][1] = 96
            with self.assertRaisesRegex(ValueError,"endpoint"):
                m.rows_for(1, s, None, None)
            codes[0,1] = [1]*4
            self.assertIsNone(m.rows_for(1, s, None, None)[-1]["first_request_offset_s"])
