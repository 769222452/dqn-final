"""Tabulate applied control, physical state deduplication, and phase evidence. No further simulations."""
from .audit_data import *
def sim(k,m):
    return load(RAW/'flights'/m/(str(k)+'.json.gz'))['data']
def physical(d):
    return digest([s[:6] for s in d['steps']])
def onset(u,v):
    return next((q['t'] for q,s in zip(u['execution'],v['execution']) if q['certified_cl']!=s['certified_cl']),None)
def phase(k,x,y):
    r=dict(k=k,base_hit=x['row']['hit'],probe_hit=y['row']['hit'],initial_w=x['requests'][0]['requested_w'])
    for t in (48,144,240,396,600,804,1056,1200):
        a,b=[v['steps'][t//3-1] for v in (x,y)]
        check(a[1]==b[1]==t,'grid')
        r[f'dD{t}']=(b[5]-a[5])/1000
        r[f'dV{t}']=b[3]-a[3]
        r[f'dh{t}']=b[2]-a[2]
    for i,(start,stop) in enumerate(((0,408),(408,804),(804,1200)),1):
        for prefix,d in [('a',x),('b',y)]:
            r[f'{prefix}_w{i}']=mean(v['requested_w']for v in d['requests'][start//12:stop//12])
            r[f'{prefix}_CL{i}']=mean(v['certified_cl']for v in d['execution'][start//3:stop//3])
    return r
def analyze():
    q=load(OUT/'review.json')
    m=load(OUT/'prior.json')
    summary=q['all19']
    a=load(R/'policies/v15.json');b=load(R/'policies/final.json')
    check(a['plan_head']==b['plan_head'] and a['correction_head'][:-1]==b['correction_head'][:-1],'policy')
    bounds=[abs(u-v)*d/2 for u,v,d in zip(a['correction_head'][-1],b['correction_head'][-1],a['delta'])]
    train=[]
    for i in range(1,5):
        f=load(R/'training'/f'round{i:02}.json')
        for j,s in enumerate(f['batch']['groups']):
            if s!='miss_short_gt10':continue
            k=f['batch']['ids'][j]
            check(k in ids('fit')and old(k,'v15')['row']['dD_km']< -10,'fit only')
            v=[z['case_G'][j] for z in f['scores'].values()]
            train.append(dict(k=k,round=i,count=len(v),base=f['base']['case_G'][j],worst=min(v),best=max(v),final=old(k)['row']['G']))
    tab('搜索中大幅短缺案例',train)
    start=[];hard=[];samples=[]
    base={k:old(k) for k in DEV}
    orig={k:old(k,'v15') for k in DEV}
    check([k for k in DEV if orig[k]['row']['dD_km']< -10]==HARD,'selected at v15')
    check(sorted(k for k in DEV if not base[k]['row']['hit'])==sorted(HARD+OTHER),'miss complement')
    for k in DEV:
        x=base[k];y=sim(k,'startW')
        check(x['plans'][0]==orig[k]['plans'][0] and not y['row']['failed'] and not x['row']['failed'],'opening/complete')
        start.append(phase(k,x,y))
        if k not in HARD:continue
        s=next(u for u in summary if u['k']==k)
        v=orig[k]
        w0=x['requests'][0]['requested_w']
        g={}
        for method,j in jobs():
            if k!=j:continue
            u=sim(k,method)
            p=physical(u)
            g.setdefault(p,[]).append(method)
            samples.append(dict(k=k,role=method,physical_path=p,hit=u['row']['hit'],category=u['row']['failure_category'],
                                dD_km=u['row']['dD_km'],dV_mps=u['row']['dV_mps'],first_cert_change=onset(x,u),
                                first_w=u['requests'][0]['requested_w'],t_end=u['row']['t_end']))
        z=[r for r in samples if r['k']==k]
        done=[r for r in z if r['category']in('COMPLETED_HIT','COMPLETED_MISS')]
        best=sim(k,s['best']) if s['best']!='ARS'else x
        sc=CASES[k]['scenario']
        ref=next(p for p in m['hard']if p['k']==k)
        hard.append(dict(seed=k,goal_km=x['row']['target_range_km'],goal_mps=x['row']['target_speed_mps'],
                         initial_dv=sc['dv'],kd_over_kl=sc['k_drag']/sc['k_lift'],w0=w0,
                         first_CL_change_s=onset(v,x),same_states=physical(v)==physical(x),guard_n=ref['guard_b'],
                         w0_requests=ref['w0_b'],v15_dD_km=s['v15_dD'],ars_dD_km=s['final_dD'],ars_dV_mps=s['final_dV'],
                         total=len(z),finished=len(done),paths=len(g),hit_paths=len(set(r['physical_path']for r in done if r['hit'])),
                         speed_ok=sum(abs(r['dV_mps'])<=25 for r in done),max_dV=max(r['dV_mps']for r in done),
                         longest_minus_goal=s['max_D'],longest_if_speed_ok=s['max_D_speed_ok'],probe=s['best'],
                         best_dD_km=s['best_dD'],best_dV_mps=s['best_dV'],score=s['min_Linf'],
                         delta_km_at_240=(best['steps'][79][5]-x['steps'][79][5])/1000,
                         delta_v_at_240=best['steps'][79][3]-x['steps'][79][3],margin=best['row']['min_margin']))
    tab('开局改动120例分阶段配对',start)
    tab('九例执行与边界',hard)
    tab('九例轨迹去重',samples)
    losses=[z for z in start if z['base_hit'] and not z['probe_hit']]
    losses_mean={f:mean(r[f]for r in losses)for f in losses[0] if f not in ('k','base_hit','probe_hit')}
    lost_high=sum(z['initial_w']>=.4 for z in losses)
    guards0=[base[k]['row']['protect_fraction'] for k in DEV if orig[k]['row']['hit']]
    k=45314010
    pulse=load(next((OPS/'diagnosis_39763533').rglob(f'{k}_pulse_96_1.json.gz')))
    ref=sim(k,'hi')
    check(physical(ref)==physical(sim(k,'dip860')) and onset(ref,pulse)==96,'pulse contrast')
    check(physical(sim(45314104,'dip820'))==physical(sim(45314104,'dip830')),'coincident path')
    check(len(set(r['k'] for r in train))==8,'training sample')
    result=dict(hard=hard,paired_losses=len(losses),loss_means=losses_mean,lost_high=lost_high,
        ahead600=sum(z['dD600']>0 for z in losses),behind1200=sum(z['dD1200']<0 for z in losses),
        guard_among_v15_hits=mean(guards0),direct_upper=bounds,
        prior_hits=[u['k']for u in summary if u['previous']],current_hits=[u['k']for u in summary if u['witness']],
        pooled_hits=[u['k']for u in summary if u['previous'] or u['witness']],
        fit_hard_best_G=max(r['best']for r in train),train_probes=sum(r['count'] for r in train))
    save(OUT/'explain.json',result)
    print('paths',sum(r['paths']for r in hard),'hit paths',sum(r['hit_paths']for r in hard))
    for name,v in result.items():
        if name not in ('hard','loss_means'):print(name,v)
    print([(r['seed']%1000,round(r['goal_km'],1),round(r['goal_mps'],1),r['paths'])for r in hard])
if __name__=='__main__':analyze()