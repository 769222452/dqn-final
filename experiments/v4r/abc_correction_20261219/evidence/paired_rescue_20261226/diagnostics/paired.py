from probe import *
from adaptive17 import return_guard as guard,return_rescue as rescue
import final
def prepared(r):
    final.ROOT=T
    j,a=prior(r)
    assert flights.publish_model(c.read(T/'models'/(j['actor']+'.json')))==j['actor']
    batch,ctx,d,base,actor=final.inputs(r)
    mid,blend=guard.blend(actor,d['imitation_heads'],ctx)
    batch['examples']=a['examples']+data(r)['examples']
    joint=guard.Joint(ctx,actor,mid)
    after,updates={},{}
    for head in ('plan','correction'):
        w=mid[head]
        after[head],updates[head]=rl.improve(head,w,*pc.feature_scale(base,initial=head=='plan'),batch,protection=ctx,joint=joint)
    raw=d['imitation_heads']
    n=len(a['examples'])
    fh,fu=rescue.weights(raw,base,batch['examples'],n)
    fresh_pre=c.read(OLD/'combined/jobs.json')['schedule'][f'r{r:02d}_fresh_0']['actor']
    f0=flights.model(fresh_pre)
    hg=c.read(T/'guard.json')[f'r{r:02d}_G_m0']['h']
    assert all(flights.model(hg)[h+'_head']==mid[h] for h in mid)
    data_key=digest([rescue.SPEC,raw,batch,ctx['sha256'],j['actor']])
    info={}
    for arm,weights,up in [('F',fh,fu),('P',after,updates)]:
        h=pack(base,d,arm,weights,up,data_key)
        info[arm]=h
        print(r,arm,[(k,v.get("veto_only",0),v["changed"],v["max_bad_projection"],weights[k]==f0[k+'_head']) for k,v in up.items()],flush=True)
    info.update(G=hg,K=j['actor'])
    save(ROOT/f'weights_{r}.json',dict(actors=info,inputs=data_key,full=n,retests=len(batch['examples'])-n,blend=blend))
    return info
def make():
    jobs={}
    orig=c.read(ROOT/'probe.json')
    for r in (2,3,17):
        actors=prepared(r)
        for k,v in orig.items():
            if not k.startswith(f'r{r:02d}_A_'):continue
            for arm in (('F','G') if '_p' in k else ('F','P')):
                jobs[k.replace('_A_',f'_{arm}_')]=dict(case=v['case'],h=actors[arm])
    return dict(sorted(jobs.items(),key=lambda item:('_p' in item[0],'_G_' in item[0], '_P_' in item[0])))
if __name__=='__main__':
    init_worker()
    jobs=make()
    save(ROOT/'paired_jobs.json',jobs)
    if '--check' not in sys.argv:
        start,stop,n=map(int,sys.argv[1:])
        run('extra'+str(start),dict(list(jobs.items())[start:stop]),n)
