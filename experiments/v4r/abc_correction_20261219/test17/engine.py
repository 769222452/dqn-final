"""One isolated, fully certified simulation per (case, protocol arm)."""
from .design import *
def fly(k,o,p):
    c.clear()
    original=ca.Flight;sim=ca.runtime();db=sim.db;normal=db.generate
    check('generate' not in vars(db) and sim.start==1262,'setup')
    m=memory(o)
    log=dict(trace=[],protect=[],change=[],tier=[],activated=[],calls=0,changes=0)
    clock=dict(t=0,level=0.,w=None,keep=False,prev=None)
    class Flight(original):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            init=float(self.cl_t)
            if o['lift']:
                self.cl_t=float(np.clip(init+o['lift'],*self.w['cl_clip']))
                self._predict()
            log['start']=[init,float(self.cl_t),list(map(float,self.x))]
        def _chain_step(self,level):
            t=self.t;v=level or 0.
            keep=bool(v==.2 and clock['prev']==.2 and o['kind']in ('keep','gate') and m['enabled'])
            w=weight(o,t,m,v)
            if (w,keep)!=(clock['w'],clock['keep']):c.core(False)['certifier'].cache.clear()
            clock.update(t=t,level=v,w=w,keep=keep,prev=v)
            cl,guard=self.desired_cl()
            log['protect'].append([t,float(self.cl_t-self.kg*self.x[2]),float(cl),bool(guard),
                float(self.q()/self.w['qmax']),float(self.est.values[0]),float(w),keep])
            return super()._chain_step(level)
    class Actor(ca.Student):
        def plan(self,env):
            prev=pc.U0 if self.u is None else self.u
            obs=pc.observe(env,self.learned,prev)
            raw=super().plan(env)
            issued=control(o,env.t,obs,raw,prev,p,m)
            log['trace'].append([env.t,obs.tolist(),raw.tolist()])
            return issued
    def select(mach,CL_des,current=None):
        check((db.level or 0.)==clock['level'],'tier changed')
        a=adjust(db,normal,clock['w'],clock['keep'],mach,CL_des,current)
        if 'nominal_index'in a:
            log['calls']+=1
            log['changes']+=int(a['nominal_index']!=a['geometry_index'])
        return a
    try:
        ca.Flight=Flight;db.generate=select
        d=ca.fly(C[k],c.NET,p,True,student=Actor)
        log['memory']=m
        d['audit']=ca.json_value(log)
        return d
    finally:
        ca.Flight=original
        del db.generate
        c.clear()
def validate(k,o,p,d):
    r=ca.validate_record(d,C[k],c.NET,PARENT,True)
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

def summary(k,d,h):
    r=d['row'];s=d['audit'];m=s['memory'];e=d['execution']
    sw=[b for a,b in zip([{'switches':0}]+e,e)if b['switches']>a['switches']]
    return dict(seed=k,hit=r['hit'],dd=r['dD_km'],dv=r['dV_mps'],G=r['G'],category=r['failure_category'],
       switches=r['n_switches'],w2switch=sum(b['requested_w']==.2 for b in sw),
       early2=sum(b['requested_w']==.2 and b['t']<200 for b in sw),
       close2=sum(a['requested_w']==b['requested_w']==.2 and b['t']-a['t']<=12 for a,b in zip(sw,sw[1:])),
       failure=r['failed'],truth=r['physical_violation'],physical=r['physical_violation'],t_end=r['t_end'],
       safety=r['min_margin'],seconds=r['wall_s'],weak=m['weak'],guard=r['protect_fraction'],
       use2=sum(a[6]>0 and b['requested_w']==.2 for a,b in zip(s['protect'],e)),
       times=[int(b[0])for b in m['checks'] if b[-1]],sha256=h)
