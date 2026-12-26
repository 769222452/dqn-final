"""Offline check of every new flight, policy identity, and selected policy hit counts."""
from pathlib import Path
import csv,gzip,hashlib,json,zipfile,math
D=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(x):return sha(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode())
def table(path):
    with (D/path).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def verify():
    hashes=json.loads((D/'archive_sha256.json').read_bytes())
    with zipfile.ZipFile(D/'flights.zip') as z:
        assert set(z.namelist())==set(hashes) and len(z.namelist())==len(hashes)
        for k in hashes:assert sha(z.read(k))==hashes[k],k
        def get(k):return json.loads(z.read(k))
        for k in hashes:
            if k.startswith('models/'):
                model=get(k)
                assert model.pop('sha256')==digest(model)==Path(k).stem
        rows={}
        for trial in ('probe','extra0','second','fixed'):
            jobs=get(trial+'.json')
            results=get(trial+'_rows.json')
            assert set(jobs)==set(results) and rows.keys().isdisjoint(jobs.keys())
            for k,v in jobs.items():
                raw='raw/'+k+'.gz'
                blob=json.loads(gzip.decompress(z.read(raw)))
                assert results[k]['sha']==hashes[raw]
                assert blob['name']==k and blob['case']==v['case'] and blob['actor']==v['h']
                assert 'models/'+v['h']+'.json' in hashes
                assert blob['body_hash']==digest(blob['data'])
                row=blob['data']['row']
                assert row==results[k]['row'] and row['controller']['policy_sha256']==v['h']
                assert row['case_id']==v['case']['case_id']
                assert row['hit']==(row['failure_category']=='COMPLETED_HIT')
                assert math.isfinite(row['G']) and -4<=row['G']<=1
                rows[k]=row
        assert len(rows)==206==sum(k.startswith('raw/') for k in hashes)
        print('Verified',len(rows),'new flights,',len(hashes),'archive members')
        fixed=get('freeze_manifest.json')
        prev=table('per_case.csv')
        assert len(prev)==205
        # Reconstruct the 28 reused rows from the frozen retention evidence.
        old=D.parent/'retention_20261226'
        index=json.loads((old/'archive_sha256.json').read_bytes())
        with zipfile.ZipFile(old/'flights.zip') as oldzip:
            def source(k):
                data=oldzip.read(k)
                assert sha(data)==index[k]
                return json.loads(gzip.decompress(data) if k.endswith('.gz') else data)
            cases={}
            for g,n in [(2,3),(3,4),(17,4)]:
                for i in range(n):
                    y=source(f'previous/retest/r{g:02d}/refs/m{i}_ref.json.gz')['record']['data']['row']
                    cases[g,y['case_id'],'K']=y
                for y in source(f'control_audit/returns/r{g:02d}/advantages.json')['pairs']:
                    if y['reference']['hit']:cases[g,y['case_id'],'K']=y['reference']
            for code,y in source('trial/final_rows.json').items():
                r,arm,i=code.split('_')
                if arm=='E' and i.startswith('m'):cases[int(r[1:]),y['row']['case_id'],arm]=y['row']
        assert len(cases)==28
        for code,x in rows.items():
            if code.startswith('fixed_'):continue
            r,arm,i=code.split('_')
            key=(int(r[1:]),x['case_id'],arm)
            assert key not in cases
            cases[key]=x
        assert len(cases)==len(prev)
        for item in prev:
            x=cases.pop((int(item['round']),item['case_id'],item['arm']))
            for field in ('hit','G','dD_km','dV_mps','failure_category','physical_violation'):
                assert str(x[field])==item[field],(item,field)
        assert not cases
        history=table('single_policy.csv')
        refs=[rows[r['source']] for r in history]
        assert sorted(y['case_id'] for y in refs)==fixed['case_inventory']
        assert all(y['controller']['policy_sha256']==fixed['models']['F'] for y in refs)
        for r,x in zip(history,refs,strict=True):
            assert r['case_id']==x['case_id'] and r['hit']==str(x['hit'])
            base=[p for p in prev if p['case_id']==x['case_id'] and p['arm']=='K']
            assert r['ever_hit']==str(any(p['hit']=='True' for p in base))
        print('Single r02 model:',sum(y['hit'] for y in refs),'/',len(refs),'distinct fit cases')
        for prefix in ('r02','r03','fixed'):
            s='q' if prefix=='fixed' else 'p'
            k,f=([rows[f'{prefix}_{arm}_{s}{i:02d}'] for i in range(12)] for arm in ('K','F'))
            assert all(x['case_id']==y['case_id'] for x,y in zip(k,f))
            print(prefix,'hits',sum(x['hit'] for x in k),sum(x['hit'] for x in f),
                  'lost',[x['seed'] for x,y in zip(k,f) if x['hit'] and not y['hit']])
if __name__=='__main__':verify()
