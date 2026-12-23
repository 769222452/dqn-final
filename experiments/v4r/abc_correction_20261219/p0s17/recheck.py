"""Local, read-only reconstruction of selection, final deployment and paired replays."""
import sys,os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from .run import *
from .extract import JOB
from collections import Counter
from statistics import mean
def meta():
    spec=load(ROOT/'protocol.json')
    check(spec['files']==code() and spec['search']==SPEC and spec['design']==digest(SPEC)and
          spec['cohorts']==digest(PANELS)and load(ROOT/'cohorts.json')==PANELS and spec['fit']==ids('fit')and
          spec['physics']==load(cloud.OUT/'protocol.json')['archived_physics']and
          spec['parent']==PARENT and spec['n']==2803 and spec['workers']==96,'protocol drift')
    k=digest(spec)
    check(load(ROOT/f'allocation_{JOB}.json')['protocol']==k,'wrong allocation identity')
    return k
def read(role,k):return load(flight_path(role,k))['data']
def receipt(name):
    return {m:{x['seed']:x for x in rows}for m,rows in load(ROOT/'receipts'/(name+'.json'))['records'].items()}
def recover(n):
    pop={'base':[blank()for _ in range(NG)]}
    records=receipt('baseline')
    select=['base']*NG;curr=pop['base'];key=meta()
    for i in range(1,n+1):
        extra=proposals(curr,i)
        records.update(receipt('train'+str(i)))
        select,curr,hist=evolve(pop,records,select,extra)
        r=load(ROOT/f'round{i}.json')
        check(r['key']==key and r['iteration']==i and r['selected']==select and r['parameters']==curr
              and r['history']==hist,'selection drift '+str(i))
        pop.update(extra)
    return pop,records,select,curr
def init_check():
    p=pc.verify_policy(load(cloud.OUT/'policies/final.json'),cfg=c.CFG)
    check(p['sha256']==PARENT,'backbone')
    MEM.update(p=p,key=meta(),params={})
    ca.runtime()
def one(item):
    m,k,s,ref=item
    if m not in MEM['params']:
        prm=load(ROOT/'policies'/(m+'.json'))
        MEM['params'][m]=digest(prm),prm['experts']
    sig,a=MEM['params'][m]
    p=flight_path(m,k);row=load(p)
    d=row['data'];h=file_sha256(p)
    check(row['model']==sig and row['role']==m and row['case']==CASES[k] and row['key']==MEM['key']
          and row['backbone']==PARENT and row['digest']==digest(d) and s==summary(k,d,h),'binding or hash')
    validate(d,MEM['p'],a,k)
    if ref:equivalent(read(ref,k),d)
    if m=='base':
        b=load(cloud.OUT/'flights/final'/f'{k}.json.gz')['data']
    else:b=read('base',k)
    x,y=b['requests'],d['requests']
    o,u=b['execution'],d['execution']
    return dict(role=m,context=d['context'],seed=k,hit=s['hit'],net=int(s['hit'])-int(b['row']['hit']),G=s['G'],
        initial_changed=int(x[0]['requested_w']!=y[0]['requested_w']),
        middle_changed=int(len(x)>34 and len(y)>34 and x[34]['requested_w']!=y[34]['requested_w']),
        any_w=int(any(p['requested_w']!=q['requested_w']for p,q in zip(x,y))),
        changed_geo=int(any((p['source'],p['target'])!=(q['source'],q['target']) for p,q in zip(o,u))),
        changed_lift=int(any(p['certified_cl']!=q['certified_cl'] for p,q in zip(o,u))),
        changed_state=int([v[:6]for v in d['steps']]!=[v[:6]for v in b['steps']]),
        tier_event0=d['trace'][0][-1],tier_event384=d['trace'][8][-1]if len(y)>34 else 'not_reached',
        seconds=s['seconds'],category=s['category'])
def verify(mode):
    last=mode=='final';key=meta();num=4 if last else (0 if mode=='baseline'else int(mode[-1]))
    pop,records,select,curr=recover(num)
    tags=['fit','reload','hold','dev']if last else [mode]
    if last:
        finish=load(ROOT/'complete.json')
        model=restore(ROOT/'frozen.json',key)
        check(model['experts']==curr and finish['job']==JOB and finish['model']==model['sha256'] and
              finish['trained']==key and finish['flights']==2803 and not finish['accessed_test'] and
              len(list((ROOT/'flights').glob('*/*.json.gz')))==2803 and
              (ROOT/'cloud/exit').read_text().strip()=='0' and
              (JOB+'|COMPLETED|96|')in (ROOT/'cloud/accounting.txt').read_text(),'wrong job')
        pop.update(final=curr,reload=curr,open=ablate(curr,True),feedback=ablate(curr,False))
    todo=[]
    for tag in tags:
        ex={'baseline':['base'],'fit':['final'],'reload':['reload'],'hold':['base','final','open','feedback'],
            'dev':['base','final','open','feedback']}.get(tag,[f'g0{tag[-1]}c{i}'for i in range(1,5)])
        table=load(ROOT/'receipts'/(tag+'.json'));rows=table['records']
        check(table['protocol']==key and table['tag']==tag and set(ex)==set(rows),'roles')
        ks=ids(tag) if tag in ('hold','dev')else (ids('fit')[:3] if tag=='reload'else ids('fit'))
        for m in ex:
            check([r['seed']for r in rows[m]]==ks,'order and panel')
            params=load(ROOT/'policies'/(m+'.json'))
            check(params==dict(role=m,parent=PARENT,key=key,experts=pop[m]),'wrong policy')
            for k,s in zip(ks,rows[m]):
                ref='final' if m=='reload'else (select[s['context']]if tag=='fit'else None)
                todo.append((m,k,s,ref))
    with ProcessPoolExecutor(max_workers=4,initializer=init_check,mp_context=get_context('spawn'))as pool:
        results=list(pool.map(one,todo,chunksize=8))
    compact=dict(protocol=key,roles=tags,rows=results,check_trajectory=True)
    save(ROOT/'review'/(mode+'_verified.json'),compact)
    print('VERIFIED',mode,len(results),'changed requests',sum(r['any_w']for r in results),
          'geometry',sum(r['changed_geo']for r in results),'actual states',sum(r['changed_state']for r in results))
    if num:
        r=load(ROOT/f'round{num}.json')
        print('selection',num,select,'fit',r['history']['fit'])
        print('contexts',[(v['bucket'],v['selected'],v['scores'][v['selected']]['hits'],v['scores'][v['selected']]['n'])for v in r['history']['contexts']])
if __name__=='__main__':verify(sys.argv[1])
