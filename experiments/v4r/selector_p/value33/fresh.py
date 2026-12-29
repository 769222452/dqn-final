"""Frozen prospective development probe. One online choice. No outcome-based sampling."""
from pilot import *
from audit import info,table
from value import MODELS,CLOCKS,features,predict,fit_score
import numpy as np
from contextlib import contextmanager
from collections import Counter
F=D/'fresh_v2'
METHOD='stage'
def freeze():
    labels=read(D/'labels.json')
    check(len(labels)==84 and all(r['observed'] for r in labels),'label panel')
    models={str(i):fit_score(labels,METHOD,i,0) for i in CLOCKS}
    grids=['x10y0','x10y1']*4+['x9y0','x9y1']*2+['x7y-1','x8y-1','x4y6','x1y8']
    cases=[];s=763133000
    old=read(B/'design.json')
    seen={a['seed'] for a in old['train']+old['eval']+read(B/'evidence/pre32.json')['cases']}
    actor=read(B/'study/models'/(old['actor']+'.json'))
    for k,g in enumerate(grids):
        while True:
            s+=1;rng=np.random.default_rng([s,7]);rng.uniform()
            if round(rng.uniform(-100.,100.),1)<0:break
        check(str(s) not in seen and not any(str(s) in name for name in actor['fit_cases']),'duplicate seed')
        x,y=map(int,g[1:].split('y'))
        z=np.random.default_rng([s,17,33])
        cases.append(dict(seed=str(s),task=f'cv17_fit_{s}_0',split='fit',tile=g,
            panel='focus' if k<8 else 'adjacent' if k<12 else 'sentinel',
            target_range_km=str(round(2187.5+12.5*x+z.uniform(0,12.5),7)),
            target_speed_mps=str(round(1325.+25*y+z.uniform(0,25),7))))
    lock.verify_profile()
    return dict(cases=cases,models=models,source=sha(Path(__file__).read_bytes()),
        estimator=sha((D/'value.py').read_bytes()),labels=sha(enc(labels)),P=lock.LOCK,
        adapter=sha((B/'retained.py').read_bytes()),pilot=sha(enc(read(D/'protocol.json'))),
        use='New fit-stream development tasks selected by location, negative initial speed offset, never by outcome. No retuning. Not a final test.',
        rule='P with opening I. Shadow teacher. At 48/576/816s take the first eligible changed plan with positive stage value, then student only. No guard.')
def proposal(model,i,o,a,b):
    return float(predict(model['reg'],features(i,o,a,b)))
@contextmanager
def online(v,plan):
    check('ONLINE' not in v.QUERY,'branch state')
    original=v.choose
    v.QUERY['ONLINE']=17
    visits=[]
    def choose(tag,heads,first,q,label):
        check(tag=='ONLINE','unexpected rollout')
        i=q['index']
        if i==0:visits.clear()
        act=original('I',None,first,q,None)
        if i not in CLOCKS or any(k['take'] for k in visits):return act
        check(label[0]==q['obs'],'teacher mismatch')
        legal=label[3] in v.rr.pc.TRAINABLE_LABEL_STATUSES and act!=label[2]
        score=proposal(plan['models'][str(i)],i,q['obs'],act,label[2]) if legal else None
        take=legal and score>0
        visits.append(dict(i=i,value=score,take=take))
        return label[2] if take else act
    try:
        v.choose=choose
        yield visits
    finally:
        v.choose=original
        del v.QUERY['ONLINE']
def work(x,arm,uid):
    plan=read(F/'frozen.json')
    check(sha(enc(plan))==uid,'plan mismatch')
    v,m,n,env=lock.runtime()
    check(v.c.teacher_model()['sha256']==v.D['teacher'],'teacher')
    case=v.case_of(x)
    check(case['scenario']['dv']<0 and arm in ('I','ONLINE'),'scope')
    p=F/'raw'/x['seed']/(arm+'.gz')
    stamp=dict(uid=uid,backend=env,case=case,tag=arm,teacher=v.D['teacher'])
    t=time.monotonic()
    def run(visits):
        if p.exists():
            u=unpack(p)
            check(u['stamp']==stamp,'identity drift')
        else:
            with m.interface(v,'P'):
                u=dict(stamp=stamp,**v.simulate(case,arm,None))
            u['choices']=list(visits)
        n.assert_clean()
        r=v.verify(u,x,arm,None)
        check(u['choices']==visits,'decision replay')
        m.check_map(u['data'],'six',v.c.CFG['actions'])
        info(r)
        if not p.exists():save(p,gzip.compress(enc(u),compresslevel=3,mtime=0))
    if arm=='I':run([])
    else:
        with online(v,plan) as visits:run(visits)
    return (x['seed'],arm,sha(p.read_bytes()),round(time.monotonic()-t,2))
def summarize(plan):
    rows=[]
    v,m,n,backend=lock.runtime()
    hashes={(s,k):h for s,k,h,t in map(json.loads,(F/'progress.jsonl').read_bytes().splitlines())}
    check(len(hashes)==32,'incomplete')
    for x in plan['cases']:
        s=x['seed']
        def get(k):
            p=F/'raw'/s/(k+'.gz')
            check(sha(p.read_bytes())==hashes[s,k],'record changed')
            return unpack(p)
        a,b=get('I'),get('ONLINE')
        z=[k['i'] for k in b['choices'] if k['take']]
        check(len(z)<=1,'more than one teacher intervention')
        if z:
            q=v.paired(x,a,b,z[0])
            check(q['status']=='MEASURED','teacher not executed')
        else:
            check(a['decisions']==b['decisions'] and all(a['data'][k]==b['data'][k] for k in ('requests','execution','plans','steps')),'noop diverged')
        r,y=[info(w['data']['row']) for w in (a,b)]
        rows.append(dict(seed=s,panel=x['panel'],tile=x['tile'],selected=48*z[0] if z else 0,
          hit0=r['hit'],hit1=y['hit'],group=r['group'],d0=r['d'],d1=y['d'],v0=r['v'],v1=y['v'],
          g0=r['g'],g1=y['g'],adv=y['g']-r['g'],physical0=r['physical'],physical1=y['physical'],
          margin0=r['margin'],margin1=y['margin'],reason0=r['reason'],reason1=y['reason']))
    table('fresh/results.csv',rows)
    print('fresh',Counter((a['hit0'],a['hit1']) for a in rows),np.mean([r['adv'] for r in rows]))
if __name__=='__main__':
    plan=freeze()
    prior=read(D/'fresh/frozen.json')
    check(sha(enc(prior))=='de22aa13fd2eb99d0475aa24f1d94bcd3aaffb7730c9f2aec504a58e2e22319a' and
          dict(plan,source=prior['source'])==prior,'only adapter may change')
    save(F/'frozen.json',enc(plan))
    uid=sha(enc(plan))
    print('frozen',uid,flush=True)
    with ProcessPoolExecutor(5,mp_context=get_context('spawn')) as pool:
        fut=[pool.submit(work,x,k,uid) for x in plan['cases'] for k in ('I','ONLINE')]
        try:
            for i,q in enumerate(as_completed(fut),1):
                receipt=q.result()
                with (F/'progress.jsonl').open('ab') as fp:fp.write(enc(receipt)+b'\n')
                print(i,*receipt[:2],receipt[-1],flush=True)
        except BaseException:
            for q in fut:q.cancel()
            raise
    summarize(plan)
