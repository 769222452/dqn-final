"""Independent transport, action, endpoint and paired comparison audit on local copies."""
from .run import *
import csv,io
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
R=ROOT/'review'
KEY='d5601a2cd9f4afc4a569569a4a98e02b3ae083c02829434298ef281aff19c211'
JOB='39777042'
def table(name,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    c.atom(R/name,buf.getvalue().encode('utf-8-sig'))
def read(name):
    with (R/name).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))

def records(tag):
    d=load(ROOT/'receipts'/f'{tag}.json')
    check(d['protocol']==KEY and d['tag']==tag,'receipt')
    return d['records']
def get(m,k):
    return load(flight_path(m,k))['data']
def compare(a,b):
    def f(x,i):return tuple(x[k]for k in i)
    def first(name,indices,dt):
        left,right=a[name],b[name]
        dif=[i for i,(x,y) in enumerate(zip(left,right)) if f(x,indices)!=f(y,indices)]
        return [dt*dif[0] if dif else '',len(dif),len(left)!=len(right)]
    shape,n,diffend=first('execution',['source','target'],3)
    state,nstate,_=first('steps',[2,3,4,5],3)
    cert,ncert,_=first('execution',['certified_cl'],3)
    act,nact,_=first('requests',['action'],12)
    return dict(first_shape=shape,changed_shape_steps=n,first_state=state,changed_state_steps=nstate,
        first_request=act,changed_requests=nact,first_certcl=cert,changed_certcl=ncert,different_length=int(diffend))

@lru_cache(None)
def frozen():return pc.verify_policy(load(cloud.OUT/'policies/final.json'),cfg=c.CFG)
def examine(item):
    split,m,r=item;k=r['seed']
    q=flight_path(m,k);h=file_sha256(q)
    z=load(q);d=z['data']
    check(z['key']==KEY and h==r['sha256'] and z['role']==m and z['case']==CASES[k] and
          z['backbone']==PARENT and z['digest']==digest(d) and summary(k,d,h)==r,'bad flight')
    x=validate(d,frozen(),m,k)
    g=d['gate'];tog=g['toggles']
    b=d if m=='zero'else get('zero',k)
    check(b['gate']['lift'][-1]==g['lift'][-1],'initial truth')
    replay=''
    if m in ('zero','legacy') and split!='fresh':
        a=('a04' if split=='fit' else 'constant')if m=='zero'else'final'
        ref=load(old.ROOT/'flights'/a/f'{k}.json.gz')
        check(ref['case']==CASES[k]and ref['digest']==digest(ref['data']),'reference')
        equivalent(d,ref['data'])
        replay=a
    if m=='guard' and not r['blend']:equivalent(d,b)
    if m in SINGLE:
        w=int(m[1:])/10
        t=next(a['t']for a in b['requests']if a['requested_w']==w)
        check(b['steps'][:int(t//3)]==d['steps'][:int(t//3)]and d['requests'][int(t//12)]['requested_w']==w,'pre-tier drift')
    anchor={'dense':'seven','long':'legacy'}.get(m,'highold'+m[7:]if m.startswith('highnew')else'zero')
    a=b if anchor=='zero'else get(anchor,k)
    ch=compare(a,d)
    if m=='dense':
        check(a['steps'][:48]==d['steps'][:48],'early clock drift')
    if m=='long' and a['gate']['state']==g['state']:equivalent(d,a)
    if m=='long' and a['gate']['state']!=g['state']:
        j,l=old.ACTIONS[a['gate']['state']],old.ACTIONS[g['state']]
        check(j[0]==l[0] and j[1]<l[1] and a['steps'][:sum(j)//3]==d['steps'][:sum(j)//3],'pre-window drift')
    pred=g['lift'][3] or ['','']
    actual=pulse(m)
    tier=actual if actual else int(m[1:])/10 if m in SINGLE else None
    tier_queries=[a['t']for a in d['requests']if a['requested_w']==tier]
    changes=g['changes'];calls=g['counts']
    dec=g['decisions']
    first=next((v[0]for v in tog),None)
    info=dict(panel=split,role=m,k=k,ref=anchor,prior=replay,targetD=x['target_range_km'],targetV=x['target_speed_mps'],
        hit=int(x['hit']),G=x['G'],dd=x['dD_km'],dv=x['dV_mps'],category=x['failure_category'],
        failed=int(x['failed']),physical=int(x['physical_violation']),end=x['t_end'],min_margin=x['min_margin'],
        switches=x['n_switches'],sec=x['wall_s'],initial=g['lift'][0],equilibrium=g['lift'][1],chosen=g['lift'][2],
        predD=pred[0],predV=pred[1],blend=g['lift'][4],n_checks=len(dec),
        event_times=' '.join(str(int(t))for t,v in tog),first=first,changes_after_zero=sum(t>0 for t,_ in tog),
        extra=sum(t not in SEVEN for t,v in tog),enabled_s=sum(max(0,min(3,e['end']-e['t']))for e in d['execution']if sum(t<=e['t']for t,_ in tog)%2),
        chosen_window=g['state'],ntie=len(dec[-1][-1])if m in ('legacy','long')and dec else 0,
        req_first48=sum(t<48 for t in tier_queries),req_later=sum(t>=48 for t in tier_queries),
        changed_tier_early=sum(t<48 and LEVELS[i]==tier and y!=z for t,i,_,y,z in g['samples']),
        changed_tier_later=sum(t>=48 and LEVELS[i]==tier and y!=z for t,i,_,y,z in g['samples']),
        **{f'q{i}':r['levels'][i] for i in range(6)},**{f'c{i}':calls[i] for i in range(6)},**{f'ch{i}':changes[i] for i in range(6)},
        ref_hit=int(a['row']['hit']),gain=x['G']-a['row']['G'],**ch)
    return info
def main(tag):
    spec=load(ROOT/'protocol.json')
    check(digest(spec)==KEY and spec['spec']==SPEC and spec['files']==code() and spec['cohorts']==digest(PANELS)
        and load(ROOT/'cohorts.json')==PANELS,'protocol')
    check(len(load(ROOT/f'allocation_{JOB}.json')['affinity'])>=96,'cpus')
    baseline={r['seed']:r for r in records('anchors')['zero']}
    expected=plan(tag,baseline)
    a=records(tag)
    check(load(ROOT/'queues'/f'{tag}.json')==expected=={m:[x['seed'] for x in v]for m,v in a.items()},'incomplete')
    groups={k:j for j in PANELS for k in ids(j)}
    items=[(groups[r['seed']],m,r)for m,rr in a.items()for r in rr]
    with ProcessPoolExecutor(max_workers=4)as pool:
        rows=list(pool.map(examine,items,chunksize=9))
    table(tag+'.csv',rows)
    print('CHECKED',tag,len(rows),Counter(x['category']for x in rows),'replayed',sum(bool(x['prior'])for x in rows))
if __name__=='__main__':main(sys.argv[1])
