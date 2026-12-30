"""Ground the eight misses and q overshoots in full archived time histories."""
from results76 import *
import raw76,coast37,moments79 as mo,terminal77 as end,deploy78,screen79 as sc
from replay77 import make_point
from safety63 import evidence

DEST=ROOT/'forensics'
def pressure(s,x,y,label,marker):
    # Event clocks are distinct. A planned target, a request, a certified command,
    # a physical step and an eventual termination may be many minutes apart.
    p=raw76.first_difference(x,y)
    a,b=evidence(x),evidence(y)
    j=next((i for i,(u,v)in enumerate(zip(x['data']['execution'],y['data']['execution']))
       if (u['certified_cl'],u['source'],u['target'])!=(v['certified_cl'],v['source'],v['target'])),None)
    z={}
    for key,u,w in (('ref',x,a),('other',y,b)):
        c=u['data']['execution'][j] if j is not None else {}
        for k in ('certified_cl','cl_target','target','source'):z[key+'_'+k]=c.get(k)
        for k in ('q_peak_kpa','q_margin','trigger','intervention','certificates','passed','time','violations',
                   'truth_violating_steps','hit','d','v'):z[key+'_'+k]=w[k]
        i=next((q for q in u['decisions']if q['t']==marker),None)
        z[key+'_q_obs']=80*pulse76.qrat(make_point(i['index'],i['obs'],i['base']))if i is not None else None
    return dict(seed=s,comparison=label,marker=marker,**p,**z)

def histories():
    fit=raw76.load_raw('learn','safety')
    old=raw76.load_raw('scout','diagnostic')
    a=readt(ROOT/'impact/guard77/local_bridge.csv')
    bridge={}
    for v in a:
        for name in ('J','K'):
            key=v['seed']+'_'+name
            blob=(STORE/'bridge77'/(key+'.xz')).read_bytes()
            check(sha(blob)==v[name+'_sha'],'bridge hash')
            bridge[key]=json.loads(lzma.decompress(blob))['u']
    cases=[]
    for k,u in fit.items():
        if not row(u)['violation']:continue
        s,arm=k.split('_',1)
        cases.append(pressure(s,fit[s+'_J'],u,arm,48*int(arm[1])))
    check(len(cases)==2,'new training overshoots')
    s='764380933'
    for a in ('limit','veto'):
        cases.append(pressure(s,old[s+'_J'],old[s+'_'+a],a,624))
    cases.append(pressure(s,bridge[s+'_J'],bridge[s+'_K'],'G on Windows',624))
    for a in ('p5_down','veto'):
        s='764380350'
        cases.append(pressure(s,old[s+'_J'],old[s+'_'+a],a,240))
    table(DEST/'q_evidence.csv',cases)
    trace=[]
    for label,data in [('learn',fit),('scout',old),('guard',bridge)]:
        for k,u in sorted(data.items()):
            s,a=k.split('_',1)
            if not any(x['seed']==s for x in cases):continue
            if a not in ('J','K','limit','veto','p5_down','p2_ease','p5_ease'):continue
            for x in u['decisions']:
                i=x['index']
                p=make_point(i,x['obs'],x['base'])
                j=pulse76.section(i)
                e=u['data']['execution'][16*i]
                trace.append(dict(source=label,seed=s,arm=a,t=x['t'],q_observed_kpa=80*pulse76.qrat(p),
                   h_m=40000.+10000.*p.obs[0],V_mps=2400.+800.*p.obs[1],r_plan=x['action'][j],
                   w_plan=x['action'][j+3],certified_cl=e['certified_cl'],target=e['target'],
                   requested_cl=e['cl_target'],actual_switches=e['switches']))
    table(DEST/'q_timeline_48s.csv',trace)
    return old,bridge

def run():
    base,bridge=histories()
    m=pulse76.verify_parent(read(D/'freeze/confirm.json'))
    beta=np.asarray(m['controller']['spec']['ramp']['one']['beta'])
    co=np.asarray(m['controller']['spec']['coast']['coef'])
    cases=readt(D/'reports/casebook59_confirm/cases.csv')
    details=[];late=[];deck=[]
    for u in cases:
        if u['class_name']not in ('missed_common','missed_teacher_only'):continue
        s=u['seed'];r=base[s+'_J']
        check(row(r)['hit']==0,'original miss')
        a=deploy78.data(r)
        d,v,*_=coast37.demands(a[13][0],co)
        data={k:u[k]for k in ('seed','target_km','target_mps','I_hit','T_hit','J_hit','choice',
              'plan_s','physical_s','J_time','J_d','J_v','J_mode')}
        deck.append(dict(**data,coast_D624=d,coast_V624=v,q_peak=evidence(r)['q_peak_kpa'],
          phase=evidence(r)['trigger']))
        for i in range(2,8):
            p=make_point(i,a[i][0],a[i][2])
            b=make_point(i-2,a[i-2][0],a[i-2][2])
            z=mo.indicator(p,b)
            details.append(dict(seed=s,sec=i*48,**z._asdict(),grade=end.tier(p.student[3]),
                w=p.student[3],r=p.student[0],q_kpa=80*pulse76.qrat(p)))
        if s+'_K' not in bridge:continue
        for i in range(21,len(a)):
            p=make_point(i,a[i][0],a[i][2]);x=tuple(a[i][1])
            y=end.apply(p,x,beta,'box')
            drops=end.prediction(p,x,beta)
            z={}
            for key,w in (('old',x[5]),('new',y[5])):
                low,high=end.residual(p,w,drops)
                z.update({key+'_'+k:f for k,f in zip(('w','gear','d_low','v_low','d_high','v_high'),(w,end.tier(w),*low,*high))})
            late.append(dict(seed=s,sec=i*48,**z))
            if x!=y:break
    check(len(deck)==8,'case list')
    table(DEST/'eight.csv',deck);table(DEST/'early_moments.csv',details);table(DEST/'late_boxes.csv',late)
    print('sealed',len(deck),len(late),len(details))
if __name__=='__main__':run()
