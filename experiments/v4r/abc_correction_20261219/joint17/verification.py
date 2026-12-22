"""Cross-check sealed complete results. Never evaluates a new scenario."""
import unittest
from .evaluate import *
from .learner import fingerprint, panel,calibrate,Predict
from .audit_pairs import EXPECTED_N

class Evidence(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(digest(fingerprint()),digest(read(ROOT/'training_design.json')))
        self.assertEqual(identity(),digest(read(ROOT/'protocol.json')))
        self.assertEqual(read(ROOT/'cohorts.json'),{str(k):v for k,v in CASES.items()})
        ledger=read(ROOT/'training_ledger.json')
        self.assertEqual(ledger,{str(k):file_sha256(ROOT/'resolved'/f'{k}.json') for k in keys('fit')})
        audit=read(ROOT/'pair_audit.json')
        self.assertEqual(audit['receipts'],digest(ledger))
        self.assertEqual(audit['overall']['n'],3364)
        self.assertEqual(len(audit['noops']),3)
        self.assertTrue(any(r['transition'] for r in audit['noops']))
        for f,expected in audit['tables'].items():
            self.assertEqual(file_sha256(ROOT/f),expected)

    def test_folds(self):
        rows=unpack(ROOT/'training_matrix.json.gz');scored=unpack(ROOT/'oof_rows.json.gz')
        self.assertEqual(Counter(z['t'] for z in rows),EXPECTED_N)
        self.assertEqual(len(scored),len(rows))
        ks=set(keys('fit'));seen=set()
        folds={}
        for j in range(5):
            m=unpack(ROOT/f'fold{j}.json.gz')
            self.assertEqual(m['design'],digest(fingerprint()))
            excluded=set(m['excluded'])
            self.assertFalse(seen&excluded)
            self.assertEqual(set(m['train']['training']),ks-excluded)
            seen|=excluded
            for k in excluded:folds[k]=j
        self.assertEqual(ks,seen)
        addr=lambda p:(p['k'],p['t'],p['tag'])
        source={addr(r):r for r in rows}
        self.assertEqual(set(source),set(map(addr,scored)))
        self.assertEqual(len(source),3364)
        self.assertTrue(all(folds[z['k']]==z['fold'] for z in scored))
        for j in range(5):
            net=Predict(unpack(ROOT/f'fold{j}.json.gz')['train'])
            for r in scored:
                if j==r['fold']:
                    self.assertEqual(r['scores'],net.scores(r['t'],r['tag'],source[addr(r)]['x']))
        cfg=read(ROOT/'calibration.json')
        for method in ['nets','control','ridge']:
            self.assertEqual(cfg[method],calibrate(rows,scored,method))
            self.assertTrue(all(len({d[0] for d in r['decisions']})==r['selected'] for r in cfg[method]['grid']))
    def test_training_and_evaluation_disjoint(self):
        art=read(ROOT/'candidate.json')['artifact']
        self.assertEqual(set(art['train']['training']),set(keys('fit')))
        self.assertTrue(set(keys('hold')).isdisjoint(keys('dev')))
        self.assertEqual(len(set(keys('fit')+keys('hold')+keys('dev'))),280)
        self.assertFalse(art['final_test'])
        self.assertFalse(read(ROOT/'release.json')['test_access'])

    def test_final_comparison(self):
        h,selector,rule,qual=reload_model()
        self.assertEqual(read(ROOT/'release.json'),release())
        for name in ('hold','dev'):
            orig=baseline(name)
            after={};before={}
            stat=read(ROOT/(name+'_report.json'))
            self.assertEqual(stat['frozen'],h)
            for k in keys(name):
                fp=ROOT/name/f'{k}.json.gz'
                self.assertEqual(file_sha256(fp),stat['files'][str(k)])
                z=unpack(fp);paired(k,orig[k],z)
                before[k]=orig[k]['row'];after[k]=z['flight']['row']
                self.assertFalse(after[k]['evidence_stats']['oracle_attempts'])
            for k,v in compare(before,after,keys(name)).items():self.assertEqual(stat[k],v)
            self.assertEqual(stat['base']['hit']+stat['gains']-stat['losses'],stat['candidate']['hit'])

    def test_reloaded_controllers(self):
        v=release()
        a=list((ROOT/'replays').glob("*.json.gz"))
        self.assertEqual(len(a),2)
        for p in a:
            r=unpack(p)
            diagnostic=p.name.endswith('_1.json.gz')
            self.assertEqual(r['enabled'],diagnostic or v['promotion'])
            self.assertIn(r['k'],keys('hold'))
            ref=unpack(ROOT/'hold'/f"{r['k']}.json.gz")['flight'] if r['enabled'] else baseline('hold')[r['k']]
            original.equivalence(r['flight'],ref)
            self.assertEqual(r['flight']['steps'],ref['steps'])
if __name__=='__main__':unittest.main(verbosity=2)
