from retest import *
from adaptive17 import return_panel as panel,open_design as grid
OLD=Path(os.environ['OLD'])
def heads(r):
    fit=c.read(A/f'fits/r{r:02d}.json')
    d=fit['diagnostics']
    assert digest(d)==fit['digest']
    base=c.read(A/'models'/(d['policy']+'.json'))
    assert base['sha256']==d['policy']
    pc.verify_policy(base,cfg=c.CFG)
    return d,base
def pack(base,d,name,heads,updates,key):
    p=deepcopy(base)
    for head,weights in heads.items():p[head+'_head']=weights
    p['return_updates']=updates
    p['fit_identity'].update(diagnostic_parent=d['policy'],diagnostic_arm=name,diagnostic_only=True,inputs=key)
    del p['sha256']
    p['sha256']=digest(p)
    return flights.publish_model(p)
def data(r):
    path=OLD/f'retest/r{r:02d}'
    y=c.read(path/'results.json')
    assert y['spec']['actor']==prior(r)[0]['actor']
    return y
def queue(r,arm,h):
    cases={'m'+str(i):p['case'] for i,p in enumerate(data(r)['rows'])} if arm!='C' else {}
    if r==17:
        points=panel.diagnostic(grid.depths(),1,12)
        save(ROOT/'panel.json',points)
        cases.update({'p%02d'%i:x['case'] for i,x in enumerate(points)})
    return {f'r{r:02d}_{arm}_{k}':dict(case=v,h=h) for k,v in cases.items()}
def jobs():
    out={}
    for r in (2,3,17):
        d,base=heads(r)
        h=pack(base,d,'I',d['imitation_heads'],{},digest(d))
        out.update(queue(r,'I',h))
        if r==17:
            h=c.read(OLD/'combined/jobs.json')['schedule']['r17_retest_0']['actor']
            assert flights.publish_model(c.read(OLD/f'combined/models/{h}.json'))==h
            out.update(queue(r,'C',h))
    return out
def run(name,job,n=4):
    save(ROOT/(name+'.json'),job)
    raw=ROOT/'raw'
    key=digest([job,digest(c.CFG),file_sha256(Path(flights.__file__))])
    with ProcessPoolExecutor(n,mp_context=get_context('spawn'),initializer=init_worker) as pool:
        futures={pool.submit(flights.work,key,k,v['case'],v['h'],c.NET,False):k for k,v in job.items()
                 if not (raw/(k+'.gz')).exists()}
        for f in b.as_completed(futures):
            k=futures[f]
            buf,d,pid=f.result()
            c.atom(raw/(k+'.gz'),buf)
            print(k,d['row']['hit'],d['row']['dD_km'],d['row']['wall_s'],flush=True)
    verify(name)
def verify(name):
    job=c.read(ROOT/(name+'.json'))
    key=digest([job,digest(c.CFG),file_sha256(Path(flights.__file__))])
    result={}
    for k,v in job.items():
        path=ROOT/'raw'/(k+'.gz')
        obj=json.loads(gzip.decompress(path.read_bytes()))
        d=obj.pop('data')
        assert obj==dict(key=key,name=k,case=v['case'],actor=v['h'],mode=c.NET,body_hash=digest(d))
        row=flights.check_flight(d,v['case'],v['h'],c.NET)
        result[k]=dict(row=row,sha=file_sha256(path))
    save(ROOT/(name+'_rows.json'),result)
    return result
if __name__=='__main__':
    init_worker()
    run('base',jobs(),3)
