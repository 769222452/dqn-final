from bench import *
import reflight39 as replay, lineage39, unittest
from unittest.mock import patch

class Reflight(unittest.TestCase):
    def test_fit_population(self):
        j,d=replay.selection()
        pairs=lineage39.registered()
        self.assertEqual(len(j),166)
        self.assertEqual(set(d),set(pairs['historical'])|set(pairs['rescue_fit']))
        self.assertFalse(set(d)&set(pairs['archive']))
    def test_cannot_replace_start(self):
        for u in [dict(restart_s=720,labels=[],events34=[]),dict(restart_s=0,labels=[2],events34=[]),
                  dict(restart_s=0,labels=[],events34=[dict(method='pace')])]:
            with self.assertRaises(ValueError):replay.verify_same({},u,None)
    def test_repeat_physics(self):
        name='newstart_contrast_one_historical_8'
        if not (D/'runs'/name/'checked.json').is_file():self.skipTest('replay experiment required')
        h,r=verified(name,True)
        for tag,q in r.items():
            u=unpack(h,tag,q['sha'])
            s=q['seed'];a=u['events34'][0]['method'] if u['events34']else None
            src=replay.bank37.where(a,'historical') if a else 'historical'
            t,k=verified(src)
            field=s+('_B' if a else '_I')
            z=unpack(t,field,k[field]['sha'])
            v=z['trials'][a] if a else z
            replay.verify_same(v,u,a)
        self.assertEqual(len(r),8)

if __name__=='__main__':unittest.main()
