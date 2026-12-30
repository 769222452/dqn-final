from unittest.mock import patch
import unittest
import explain58 as x

class TestFailureBreakdown(unittest.TestCase):
    def test_not_unreachable(self):
        self.assertEqual(x.category(0,0,0,0),'no_witness')
        self.assertEqual(x.category(0,1,0,0),'teacher_alone')
        self.assertEqual(x.category(0,1,2,0),'extra_program')
        self.assertEqual(x.category(0,0,2,1),'actual_menu')
        self.assertEqual(x.category(1,0,1,0),'already_hit')
        with self.assertRaises(ValueError):x.category(0,1,1,2)

    def test_commit_precedes_scoring(self):
        settings=x.cv.settings()['prior']
        self.assertEqual(x.why(12,13,None,'x',None,settings),'earlier_program_committed')
        self.assertEqual(x.why(None,13,None,'x',None,settings),'no_estimator')
        self.assertEqual(x.why(13,13,'x','x',1,settings),'reference_overridden')
        p=(1,1,.98,1,1)
        with patch.object(x.cv,'scores',return_value=(1,.06,False,False,True,1)):
            self.assertEqual(x.why(13,13,None,'x',p,settings),'gain_below_threshold')
        with patch.object(x.cv,'scores',return_value=(1,.3,False,False,True,1)):
            self.assertEqual(x.why(13,13,None,'x',p,settings),'other_program_ranked_first')

    def test_exclude_evaluation(self):
        for group in ('development','archive','confirm','focus_confirm','attribution56'):
            with self.assertRaises(ValueError):x.review(group,None,None,None)

    def test_count_once(self):
        r=dict(seed='1',I=0,T=1,J=0,I_lost=0,T_not_covered=1,both_gained=0,classification='actual_menu')
        self.assertEqual(x.describe([r])['actual_menu'],1)
        with self.assertRaises(ValueError):x.describe([r,r])
        with self.assertRaises(ValueError):x.describe([dict(r,J=1)])
