"""Tests for paired retrospective flight windows."""
from copy import deepcopy
import unittest

import phase70 as p


def fake(extra=0):
    return {'steps': [[3*i,3*i+3,24000,1400+extra*int(i>=192),0,5000*(i+1)+1000*extra*int(i>=192),
                       0,float(i<192)*0.2,4,4,int(i>=193),0.2,''] for i in range(400)],
            'requests':[{'t':12*i,'requested_w':float(i<48)*0.2} for i in range(100)]}


class TestPhase(unittest.TestCase):
    def setUp(self):
        self.d=fake()
        self.r=dict(d=-12.0,v=-30,G=0,time=1200,violation=0,reason='COMPLETED_MISS',hit=0)
        x=dict(seed='2',choice='fallback',physical_s='576',target_km=2012,target_mps=1430)
        for k in 'ITJ':
            x.update({k+'_'+f:str(self.r[f]+(8 if k=='J' and f in ('d','v') else 0)) for f in ('d','v','G','hit','time')})
        x['J_hit']='1'
        self.x=x
        self.raw=dict(I=self.d,T=self.d,J=fake(8))

    def test_exact_threshold(self):
        p.endpoint(self.d,self.x,self.r,'I')
        p.endpoint(self.raw['J'],self.x,dict(self.r,d=-4,v=-22,reason='COMPLETED_HIT',hit=1),'J')

    def test_clock(self):
        self.d['requests'][45]['t']+=3
        with self.assertRaises(Exception):
            p.endpoint(self.d,self.x,self.r,'I')

    def test_phase_boundary(self):
        a=p.window(self.d,0,576)
        b=p.window(self.d,576,1200)
        self.assertEqual((a['n_requests'],b['n_requests'],a['zero'],b['zero']),(48,52,0,1))
        self.assertEqual((a['n_switch'],b['n_switch']),(0,1))
        with self.assertRaises(Exception): p.window(self.d,577,900)

    def test_changed_prefix(self):
        self.raw['J']['steps'][191][3]+=0.1
        with self.assertRaises(Exception): p.paired(self.x,'x',self.raw,'low')

    def test_summary(self):
        q,v=p.paired(self.x,'x',self.raw,'low')
        sums,tracks=p.statistics([q],v)
        self.assertEqual(sums[0]['both_gap_narrowed'],1)
        self.assertEqual(sums[0]['recovered'],1)
        self.assertEqual(tracks[-1]['median_diff_km'],8)
        self.assertEqual(sums[0]['median_diff_extra_v'],-5)
        with self.assertRaises(Exception): p.statistics([q,q],v+v)
        with self.assertRaises(Exception): p.statistics([q],v[1:])

    def test_reject_early_and_terminal_drift(self):
        for fault in ('early','time','end','nonfinite'):
            d=deepcopy(self.d)
            if fault=='early': d['steps'].pop()
            if fault=='time': d['steps'][150][1]+=1
            if fault=='end': d['steps'][-1][5]+=1
            if fault=='nonfinite': d['steps'][100][3]=float('nan')
            with self.assertRaises(Exception): p.endpoint(d,self.x,self.r,'I')
