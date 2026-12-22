"""Checks for a complete run. No fitting, flights, or independent test data."""
from .advantage import *
from .report import rows
from .admission import compare
import unittest

def files(dirname,split):
    f={int(x.name.split('.')[0]):x for x in (OUT/dirname).glob("*.json.gz")}
    check(set(f)==set(keys(split)),"case set changed")
    return f

class Validation(unittest.TestCase):
    def test_train_identity_and_pair_totals(self):
        book=read(OUT/'frozen_policy.json')['data']
        paths=files('train','fit')
        self.assertEqual({str(k):file_sha256(p) for k,p in paths.items()},book['cases'])
        have={int(z['k']) for z in rows('pairs.csv') if z['eligible']=='True'}
        self.assertEqual(set(book['fit_ids']),have)
        self.assertEqual(len(book['fit_ids']),len(have))
        self.assertEqual(set(int(z['k']) for z in rows('oof.csv')),have)
        tr=read(OUT/"fit_report.json")
        self.assertEqual(sum(tr[x]for x in ('positive','negative','zero')),len(have))
        for k,path in paths.items():
            p=unpack(path)
            validate_pair(p,k)
            self.assertEqual(k in have, 'advantage' in p)

    def test_release(self):
        h=frozen()[0]
        decision=read(OUT/'decision.json')
        self.assertEqual(decision['frozen'],h)
        self.assertFalse(decision['test_access'])
        self.assertEqual(decision['unchanged_parent'],model(15)['sha256'])
        self.assertEqual(decision['promote'],all(read(OUT/(k+'_result.json'))['admit'] for k in ('hold','dev')))
        replay=read(OUT/'controller_replay.json')
        self.assertEqual([z['diagnostic']for z in replay],[True,False])
        self.assertEqual([z['used_candidate']for z in replay],[True,decision['promote']])
        self.assertTrue(all(z['equivalent']for z in replay))

    def test_development_and_hold(self):
        sid,selector=frozen()
        for name in ('hold','dev'):
            ids=keys(name)
            self.assertFalse(set(ids)&set(keys('fit')))
            summary=read(OUT/(name+'_result.json'))
            report={int(x['k']):x for x in rows(name+'_pairs.csv')}
            self.assertEqual(set(report),set(ids))
            self.assertEqual(summary['frozen'],sid)
            baseline={k:unpack(path) for k,path in files('hold_v15','hold').items()} if name=='hold' else dict(archive(15,True))
            old={};new={}; switched=0
            for k,path in files(name+'_policy',name).items():
                p=unpack(path)
                self.assertEqual(p['frozen'],sid)
                self.assertEqual(p['run'],run_id())
                a=baseline[k];b=p['flight']
                old[k]=a['row'];new[k]=b['row']
                validate(a,CASES[k]);validate(b,CASES[k])
                self.assertEqual(report[k]['baseline'],str(old[k]['hit']))
                self.assertEqual(report[k]['candidate'],str(new[k]['hit']))
                self.assertAlmostEqual(float(report[k]['reward_gain']),new[k]['G']-old[k]['G'],places=11)
                e=p['event']
                if e:
                    self.assertEqual(selector(e['x']),e['decision'])
                if e and e['decision']['apply']:
                    switched+=1
                    j=int(e['t']/12)
                    self.assertEqual(a['requests'][j]['action'],e['a'])
                    self.assertEqual(a['requests'][j]['delta_cl'],b['requests'][j]['delta_cl'])
                    self.assertEqual(b['requests'][j]['action'],neighbor(e['t'],e['raw_w'],e['a']))
                    self.assertEqual(sum('unmodified_action'in t for t in b['requests']),1)
                else:
                    equivalence(a,b)
            self.assertEqual(switched,summary['applied'])
            for key,value in compare(old,new,ids).items():
                self.assertEqual(summary[key],value)

    def test_single_head_contrast(self):
        from .head_eval import patch
        before={};after={}
        for k,path in files('hold_head','hold').items():
            a=unpack(OUT/'hold_v15'/f'{k}.json.gz')
            b=unpack(path)
            self.assertEqual(b["head_sha256"],patch()["sha256"])
            self.assertEqual(a['plans'][0],b['plans'][0])
            self.assertEqual(a['requests'][:4],b['requests'][:4])
            validate(b,CASES[k])
            before[k]=a['row'];after[k]=b['row']
        result=read(OUT/'head_result.json')
        for key,value in compare(before,after,keys('hold')).items():
            self.assertEqual(result[key],value)

    def test_diagnosis_counts(self):
        hist=rows('group_pairs.csv')
        self.assertEqual(len(hist),120)
        self.assertEqual(len({x["k"]for x in hist}),120)
        self.assertEqual(sum(x['group']=='regressed'for x in hist),8)
        self.assertEqual(sum(x['group']=='never'for x in hist),12)
        self.assertEqual(sum(x['group']=='fixed_only'for x in hist),2)
        self.assertEqual(sum(x['v14']=='True' for x in hist),101)
        self.assertEqual(sum(x['v14']=='True' and x['v15']=='False' for x in hist),4)
        self.assertEqual(sum(x['v14']=='False' and x['v15']=='True' for x in hist),1)
        self.assertEqual(len(rows('opportunities.csv')),280)
        self.assertEqual(read(OUT/'order_sensitivity.json')['fits'][0]['relative_to_v15'],0)
        self.assertEqual(read(OUT/'learnability.json')['hit_changes'],3)
        self.assertTrue((OUT/'修正与优势.pdf').read_bytes().startswith(b'%PDF'))

if __name__=="__main__":unittest.main(verbosity=2)
