"""Reconstruct the active lower bounds and compare actual execution, offline only."""
from .stats import *
def guard_sources(d):
    cfg=c.CFG
    p=cfg['protection'];atm=cfg['atmosphere'];lim=cfg['mission']['limits']
    low,high=cfg['actions']['cl_clip'];vehicle=cfg['vehicle']
    h0=lim['altitude_m'][0]+p['floor_buffer_m']
    counts=Counter()
    for i,(t,u,y,flag,f,l,_,_)in enumerate(d['audit']['protect']):
        h,v,gamma,_=d['steps'][i-1][2:6] if i else d['audit']['start'][-1]
        radius=atm['R_earth']+h
        accel=atm['g0']*(atm['R_earth']/radius)**2-v*v/radius
        k=min(max(l,.7),1.3)if p['use_lift_estimate']else 1.
        level=vehicle['mass_kg']*accel/(f*lim['dynamic_pressure_pa_max']*vehicle['reference_area_m2'])/k
        q=level*(1+p['kp']*(f/p['q_ratio']-1))-p['kg']*gamma
        floor=(level*(1+p['floor_gain']*(h0-h)/p['floor_buffer_m'])-p['kg']*gamma)if h<h0 else -math.inf
        chosen=max(u,q,floor)
        check(abs(min(high,max(low,chosen))-y)<1e-10 and (chosen>u)==flag,'guard mismatch')
        source='altitude' if floor>max(u,q) else 'pressure' if q>u else 'request'
        counts[source]+=1
        counts['clip']+=int(abs(chosen-y)>1e-10)
    return dict(pressure=counts['pressure'],floor=counts['altitude'],requested=counts['request'],clip=counts['clip'])
def controls():
    rows=[]
    for k in CORE:
        base=get('zero',k)
        for m,o in PROBES.items():
            d=get(m,k);v=d['row']
            diff=compare(base,d)
            e=d['execution'];old=base['execution']
            pairs=list(zip(e,old,d['audit']['protect'],base['audit']['protect']))
            n1=n2=n3=n4=den=0
            for a,b,f,g0 in pairs:
                plan=abs(a['cl_target']-b['cl_target'])>1e-10
                if not plan:continue
                den+=1
                if abs(f[2]-g0[2])<=1e-10:n1+=1
                if a['certified_cl']==b['certified_cl']:n2+=1
                if f[3]and g0[3]:n3+=1
                if f[3]and g0[3]and a['certified_cl']==b['certified_cl']:n4+=1
            rows.append(dict(k=k,arm=m,group=family(o),**guard_sources(d),changed_cl_steps=den,
               same_desired=n1,same_certified=n2,guarded_both=n3,guarded_same_cert=n4,
               start_diff=diff['first_state'],different_state_steps=diff['changed_state_steps'],n=len(e),
               onset_request=diff['first_request'],onset_geom=diff['first_shape'],onset_CL=diff['first_certcl'],
               hit=int(v['hit']),dd=v['dD_km'],dv=v['dV_mps'],margin=v['min_margin']))
    table('mechanisms.csv',rows)
    for k in CORE:
        for f in ('ref','q','end','joint'):
            test=[r for r in rows if r['k']==k and r['group']==f]
            print(k,f,*[sum(r[u]for r in test)for u in ['pressure','floor','changed_cl_steps','same_certified','guarded_same_cert']],
                  'identical',sum(not r['different_state_steps']for r in test))
def tiers():
    collect=[]
    for tag,keys in [('prior',CO),('replication',NEW)]:
        for k in keys:
            w2=get(tag+'w2',k);keep=get(tag+'keep',k);gate=get(tag+'gate',k)
            for m,base,d in [('w2',get('ref',k),w2),('keep',w2,keep),('gate',keep,gate)]:
                diff=compare(base,d)
                times=[x[0]for x in d['audit']['memory']['checks']if x[-1]]
                eligible2=[x[0]for x,e in zip(d['audit']['protect'],d['execution'])if x[6]and e['requested_w']==.2]
                used=[x[0]for x in d['audit']['protect']if x[7]]
                a,b=base['row'],d['row']
                e,f=base['execution'],d['execution']
                sw=lambda x:Counter(z['requested_w']for z,y in zip(x,[{'switches':0}]+x)if z['switches']>y['switches'])
                p,q=sw(e),sw(f)
                check(sum(p.values())==a['n_switches'] and sum(q.values())==b['n_switches'],'switch data')
                collect.append(dict(panel=tag,k=k,contrast=m,**diff,
                  first_on=times[0]if times else '',first_active_02=eligible2[0] if eligible2 else '',
                  first_relaxed_keep=used[0]if used else '',hit_diff=int(b['hit'])-int(a['hit']),
                  delta_switches=b['n_switches']-a['n_switches'],delta_02=q[.2]-p[.2],
                  delta_G=b['G']-a['G']))
    table('tier_transitions.csv',collect)
    for tag in ['prior','replication']:
        for arm in ARMS:
            p=[r for r in collect if r['panel']==tag and r['contrast']==arm]
            print(tag,arm,'total switch delta',sum(r['delta_switches']for r in p),'at .2',sum(r['delta_02']for r in p),
                  'different geometries',sum(r['first_shape']!=''for r in p),'active',sum(r['first_active_02']!=''for r in p))
if __name__=='__main__':{'controls':controls,'tiers':tiers}[sys.argv[1]]()