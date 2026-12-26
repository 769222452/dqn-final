"""Recompute paired task outcomes. Diagnostic policy IDs cannot enter formal admission."""
import csv,io
from math import fsum
from adaptive17 import return_rescue as rr,contract as t
from probe import *

DEST=ROOT.parent/'report'
DEST.mkdir(exist_ok=True)
def record(name,rows):
    s=io.StringIO()
    w=csv.DictWriter(s,list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    (DEST/(name+'.csv')).write_bytes(s.getvalue().encode('utf8'))

def entry(file):
    return json.loads(gzip.decompress(file.read_bytes()))

def reference(r):
    j,a=prior(r)
    retest=data(r)
    points={}
    for i,v in enumerate(retest['rows']):
        file=OLD/f'retest/r{r:02d}/refs/m{i}_ref.json.gz'
        assert file_sha256(file)==retest['refs'][f'm{i}_ref']
        y=entry(file)['record']
        b.roll.verify(y,v['case'],j['actor'])
        points[f'm{i}']=dict(kind='rows',case=v['case'],collector=j['actor'],reference=b._outcome(y))
    k=0
    for i,(v,res) in enumerate(zip(j['selected'],a['pairs'],strict=True)):
        if not v['student_hit']: continue
        assert v['case']['case_id']==res['case_id'] and res['reference']['hit']
        points[f's{k}']=dict(kind='sentinels',case=v['case'],collector=j['actor'],reference=res['reference'])
        k+=1
    assert k==2
    return points

def first_request(r,ix,key):
    ref=entry(OLD/f'retest/r{r:02d}/refs/m{ix}_ref.json.gz')['record']['data']
    branch=entry(ROOT/'raw'/(key+'.gz'))['data']
    def first(field,fields,step):
        for j,(x,y) in enumerate(zip(ref[field],branch[field],strict=True)):
            a=[x[k] for k in fields]; z=[y[k] for k in fields]
            if a!=z:return j*step,a,z
        return None,None,None
    t0,a,z=first('requests',['action'],12)
    t1,old,new=first('execution',['certified_index','source','target'],3)
    return dict(round=r,seed=ref['row']['seed'],request_s=t0,before=a,after=z,execution_s=t1,
                cert_source_target_before=old,cert_source_target_after=new)

def main():
    init_worker()
    totals=[]; lines=[]; steps=[]; screens={};challenges={}; db={}; tickets={}
    for name in ['probe','extra0','second']:
        group=verify(name)
        assert not db.keys()&group.keys()
        db.update(group)
        tickets.update(c.read(ROOT/(name+'.json')))
    assert len(db)==177 and len(tickets)==177
    for k,archived in c.read(T/'final_rows.json').items():
        if '_E_m' in k:
            assert k not in db and file_sha256(T/'raw'/(k+'.gz'))==archived['sha']
            assert entry(T/'raw'/(k+'.gz'))['data']['row']==archived['row']
            db[k]=archived
            tickets[k]=c.read(T/'final.json')[k]
    assert len(db)==188
    points=c.read(ROOT/'panel.json')
    assert points==panel.diagnostic(grid.depths(),1,12,suite=12)
    def row(r,n,arm,case):
        k=f'r{r:02d}_{arm}_{n}'
        x=db[k]['row']
        assert tickets[k]['case']==case and x['controller']['policy_sha256']==tickets[k]['h']
        return x
    def add(kind,r,arm,case,model,x):
        lines.append(dict(split=kind,round=r,arm=arm,seed=case['scenario']['seed'],case_id=case['case_id'],
                          target_km=case['target']['range_km'],target_mps=case['target']['speed_mps'],
                          **{k:x[k] for k in b.OUTCOME_FIELDS},sha256=model))
    for r in (2,3,17):
        roles=c.read(ROOT/f'weights_{r}.json')['actors']
        pts=reference(r)
        raw={}
        for arm in 'KAEFP':
            for name,p in pts.items():
                if arm=='K':
                    x=p['reference']
                    h=p['collector']
                else:
                    x=row(r,name,arm,p['case'])
                    h=x['controller']['policy_sha256']
                    if arm in 'FP':
                        assert h==roles[arm]
                        raw.setdefault('fresh' if arm=='F' else 'protected',[]).append(x)
                    if arm=='F' and name.startswith('m'):
                        steps.append(first_request(r,int(name[1:]),f'r{r:02d}_{arm}_{name}'))
                add('memory' if name.startswith('m') else 'sentinel',r,arm,p['case'],h,x)
        chosen=dict(fresh=roles['F'],protected=roles['P'])
        fit=list(pts.values())
        rows=rr.compress(fit,chosen,raw)
        checksums={k:v['sha'] for k,v in db.items() if k.startswith(f'r{r:02d}_') and k[4] in 'PF' and '_p' not in k}
        result=rr.decide(fit,chosen,rows,roles['K'],digest(checksums),
                         flights.model(roles['F'])['return_updates'],digest(pts))
        challenges[str(r)]=result
        print('FIT',r,result['chosen'],result['outcomes'])
        if r==17: continue
        arms={}
        for arm in 'KAEFG':
            group=[]
            for i,p in enumerate(points):
                x=row(r,f'p{i:02d}',arm,p['case'])
                group.append(x)
                add('diagnostic',r,arm,p['case'],x['controller']['policy_sha256'],x)
            arms[arm]=group
        checks={a+'_'+d:panel.assess(points,arms[a],arms[d]) for a,d in
                [('K','F'),('G','F'),('K','G'),('K','A'),('K','E')]}
        screens[str(r)]=checks
        print('CHECK',r,[(k,v['reasons'],v['lost_ids']) for k,v in checks.items()])
    for kind in ('memory','sentinel','diagnostic'):
        for r in ([2,3,0] if kind=='diagnostic' else [2,3,17,0]):
            samples=[x for x in lines if x['split']==kind and (not r or r==x['round'])]
            for arm in sorted({x['arm'] for x in samples}):
                get=lambda a:{(x['round'],x['seed']):x for x in samples if x['arm']==a}
                baseline=get('K'); trial=get(arm)
                assert set(trial)==set(baseline)
                rescued=sum(x['hit'] and not baseline[i]['hit'] for i,x in trial.items())
                lost=sum(not x['hit'] and baseline[i]['hit'] for i,x in trial.items())
                mae=lambda k:fsum(abs(x[k]) for x in trial.values())/len(trial)
                totals.append(dict(split=kind,round=r or 'aggregate',arm=arm,n=len(trial),
                                   hits=sum(x['hit'] for x in trial.values()),rescued=rescued,lost=lost,
                                   mean_G=fsum(x['G'] for x in trial.values())/len(trial),
                                   mae_km=mae('dD_km'),mae_mps=mae('dV_mps'),
                                   violations=sum(x['physical_violation'] for x in trial.values()),
                                   incomplete=sum(not x['failure_category'].startswith('COMPLETED') for x in trial.values())))
    assert len(lines)==205
    record('per_case',lines)
    record('summary',totals)
    record('execution',steps)
    save(DEST/'fit_decisions.json',challenges)
    save(DEST/'diagnostic_pairs.json',screens)
    print('validated',177,'new',len(lines)-177,'archived')
if __name__=='__main__':main()
