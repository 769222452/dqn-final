"""Use exactly the test17 ref actuator. Validate against the actual trial hash.
The validator below is copied from test17.engine.validate with that identity change only.
"""
from test17.engine import C,control,memory,weight,audit
from .design import *
def validate(k,o,p,d):
    r=ca.validate_record(d,C[k],c.NET,p['sha256'],True)
    c.validate_outcome(r,cfg=c.CFG)
    stats=r['evidence_stats']
    check(r['seed']==k and not d['labels']and r['level']=='L2' and
        stats['oracle_attempts']==stats['oracle_accepted']==0 and not any(stats['oracle_solver_calls'].values()),'identity')
    audit.execution(d);audit.requests(d,p,c.CFG['actions']);audit.outcome(d,C[k]['target'])
    log=d['audit'];init,chosen,x0=log['start']
    check(abs(chosen-float(np.clip(init+o['lift'],*c.CFG['actions']['cl_clip'])))<1e-12 and
          abs(log['trace'][0][1][16]/10-chosen)<1e-12,'cl initial')
    first=d['requests'][0];a=c.CFG['actions']
    dc=a['cl_levels'][audit.nearest(a['cl_levels'],first['continuous_cl']-chosen)]
    check(dc==first['delta_cl']and float(np.clip(chosen+dc,*a['cl_clip']))==d['execution'][0]['cl_target'],'request')
    m=memory(o);prev=pc.U0;last=None;delta=np.asarray(p['delta'])
    heads=[[np.asarray(b,float)for b in p[n]]for n in ('plan_head','correction_head')]
    check(len(log['protect'])==len(d['execution']),'protection')
    for i,((t,u),(t0,x,raw))in enumerate(zip(d['plans'],log['trace'],strict=True)):
        x=np.asarray(x);raw=np.asarray(raw)
        check(t==t0==48*i and np.isfinite(x).all() and np.array_equal(x[-6:],prev),'trace')
        mu,sd=pc.feature_scale(p,initial=(not i))
        z=pc.forward(heads[int(i>0)],((x-mu)/sd)[None,:])[0][0]
        want=np.clip(prev+pc.squash(z,-delta,delta),*p['bounds']) if i else pc.squash(z,*np.asarray(p['bounds']))
        check(np.allclose(want,raw,rtol=1e-10,atol=1e-10),'network')
        check(np.array_equal(u,control(o,t,x,raw,prev,p,m)),'dispatch')
        prev=np.array(u)
        for j in range(i*16,min(len(d['execution']),(i+1)*16)):
            now,pr,des,guard,ratio,kl,w,keep=log['protect'][j]
            v=d['execution'][j]['requested_w']
            check(now==3*j and w==weight(o,now,m,v)and keep==bool(v==.2 and last==.2 and
                  o['kind']in ('keep','gate') and m['enabled']),'selector')
            last=v
    b=log['memory']
    check(m['weak']==b['weak'] and m['enabled']==b['enabled'] and
          np.allclose(m['checks'],b['checks'],rtol=0,atol=1.e-8),'gate mismatch')
    check(abs(r['protect_fraction']-sum(v[3]for v in log['protect'][:stats['committed_steps']])/max(1,stats['committed_steps']))<1e-8,'protection count')
    return r


def simulate(k,p):
    d=e.fly(k,e.option(),p)
    validate(k,e.option(),p,d)
    return d

def summary(k,d):
    r=d['row']
    return dict(seed=k,hit=int(r['hit']),failed=int(r['failed']),physical=int(r['physical_violation']),
        G=r['G'],dd=r['dD_km'],dv=r['dV_mps'],switches=r['n_switches'],margin=r['min_margin'],
        category=r['failure_category'],protect=r['protect_fraction'],end=r['t_end'],seconds=r['wall_s'],
        prefix=digest([d['steps'][:16],d['execution'][:16],d['plans'][0],d['requests'][:4]]))
