"""Evidence review and matched post-hoc statistics. Does not start a simulator or select a deployment model."""
from .design import *
import csv,math,io,sys
from collections import Counter
from statistics import mean
from pathlib import Path
from ars17.engine import equivalent
from ars17.evaluate import paired,differences
R=cloud.OUT
OPS=R.parent.parent
RAW=ROOT/'raw'
OUT=ROOT/'review'
def tab(name,rows):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    c.atom(OUT/(name+'.csv'),s.getvalue().encode('utf-8-sig'))
def ratio(d,v):return max(abs(d)/5.,abs(v)/25.)
def key(row):return (int(not row['hit']),int(row['failed']),ratio(row['dD_km'],row['dV_mps']),row.get('role',''))
def stats(r,k,m):
    return dict(k=k,role=m,goal_km=r['target_range_km'],goal_mps=r['target_speed_mps'],hit=r['hit'],G=r['G'],
                failed=r['failed'],category=r['failure_category'],dD_km=r['dD_km'],dV_mps=r['dV_mps'],
                score=ratio(r['dD_km'],r['dV_mps']),t=r['t_end'],margin=r['min_margin'],switches=r['n_switches'],
                protection=r['protect_fraction'],physical=r['physical_violation'],seconds=r['wall_s'])
def old(k,role='final'):
    z=load(R/'flights'/role/(str(k)+'.json.gz'))
    r=z['data']
    check(z['model']==(FINAL if role=='final' else audit.V15)and z['case']==CASES[k] and digest(r)==z['digest'],'wrong reference')
    audit.outcome(r,CASES[k]['target'])
    return r
def match(k,a,b):
    x,y=a['requests'],b['requests']
    e,f=a['execution'],b['execution']
    p,q=a['row'],b['row']
    def cap(r):
        i=int(r['t']//400)
        return int(r['retained'][i]>r['capped'][i]+1e-12)
    return dict(k=k,**differences(a,b),delta_km=q['dD_km']-p['dD_km'],delta_mps=q['dV_mps']-p['dV_mps'],
                w0_a=sum(r['requested_w']==0 for r in x),w0_b=sum(r['requested_w']==0 for r in y),
                w_cont_changed=sum(r['continuous_w']!=s['continuous_w']for r,s in zip(x,y)),
                w_levels_changed=sum(r['requested_w']!=s['requested_w']for r,s in zip(x,y)),
                cl_request_changed=sum(r['delta_cl']!=s['delta_cl']for r,s in zip(x,y)),
                cert_cl_changed=sum(r['certified_cl']!=s['certified_cl']for r,s in zip(e,f)),
                geo_changed=sum((r['source'],r['target'])!=(s['source'],s['target'])for r,s in zip(e,f)),
                guard_a=round(p['protect_fraction']*len(e)),guard_b=round(q['protect_fraction']*len(f)),
                qcap_a=sum(map(cap,x)),qcap_b=sum(map(cap,y)))
def cross_panel():
    result={}
    for split in ('fit','hold','dev'):
        rec=[]
        for k in ids(split):
            d=old(k,'v15');b=old(k)
            u=d['row'];v=b['row'];sc=CASES[k]['scenario']
            t=240;pos=d['steps'][t//3-1]
            rec.append(dict(split=split,seed=k,v15_short=u['dD_km']< -10.,delta_km=v['dD_km']-u['dD_km'],
                            final_hit=v['hit'],v15_hit=u['hit'],initial_dv=sc['dv'],kdkl=sc['k_drag']/sc['k_lift'],
                            guard=u['protect_fraction'],B240=pos[3]-(1000*u['target_range_km']-pos[5])/(1200-t)))
        result[split]=rec
    groups=lambda records,flag:[r for r in records if r['v15_short']==flag]
    threshold=mean(mean(r['B240'] for r in groups(result['fit'],flag))for flag in (False,True))
    table={}
    for group,recs in result.items():
        flagged=[r for r in recs if r['B240']<threshold]
        table[group]=dict(n=len(recs),flagged=len(flagged),short_flagged=sum(r['v15_short']for r in flagged),
                          v15_hit_flagged=sum(r['v15_hit']for r in flagged),
                          final_hit_flagged=sum(r['final_hit']for r in flagged))
        for label,flag in [('short',True),('rest',False)]:
            g=groups(recs,flag)
            table[group][label]=dict(n=len(g),after_hit=sum(r['final_hit'] for r in g),initial_dv=mean(r['initial_dv']for r in g),
                                      ratio=mean(r['kdkl']for r in g),guard=mean(r['guard']for r in g),avg_gain=mean(r['delta_km']for r in g))
    table['fit_threshold']=threshold
    tab('历史三组',sum(result.values(),[]))
    return table
def history():
    rows=[];prior={k:[]for k in HARD+OTHER}
    for sub,rr in [('center17',[1]),('gen5',range(2,6)),('gen15',range(6,16))]:
        base=OPS/sub/'verified'
        check(load(base/'cohorts.json')==c.cohort(False) and
              load(base/'identity.json')['physics']['sha256']==load(R/'protocol.json')['archived_physics'],'old environment drift')
        for i in rr:
            for arm in ('fixed','morph'):
                path=base/arm/f'development_v{i:02}/flights.jsonl'
                data=[json.loads(t)for t in path.read_bytes().splitlines()]
                check(len(data)==len(DEV)and sorted(d['seed']for d in data)==sorted(DEV),'original panel')
                for u in data:
                    k=u['seed']
                    if k not in prior:continue
                    t=CASES[k]
                    check(t['case_id']==u['case_id'] and t['target']['range_km']==u['target_range_km'] and
                          t['target']['speed_mps']==u['target_speed_mps'] and u['controller']['morph']==(arm=='morph'),'pair identity')
                    c.validate_outcome(u,cfg=c.CFG)
                    m=arm+str(i)
                    if u['hit'] and arm=='morph':prior[k].append(m)
                    rows.append(stats(u,k,m))
    for k in HARD:
        teacher=load(OPS/'diagnosis_39763533/teacher'/f'{k}.json.gz')
        check(teacher['case']==CASES[k],'teacher')
        r=teacher['row'];c.validate_outcome(r,cfg=c.CFG)
        rows.append(stats(r,k,'teacher'))
    for k,m in [(45314008,'ramp3'),(45314070,'hold_83'),(45314010,'pulse_96_1'),(45314119,'late1152')]:
        f=next((OPS/'diagnosis_39763533').rglob(f'{k}_{m}.json.gz'))
        d=load(f); r=d['row']
        check(d['case']==CASES[k] and r['hit'],'intervention')
        audit.execution(d);audit.outcome(d,CASES[k]['target'])
        if m in ('ramp3','hold_83'):
            audit.requests(d,load(R/'policies/v15.json'),c.CFG['actions'])
            prior[k].append(m)
        rows.append(stats(r,k,m))
    tab('既往证据',rows)
    return prior
def baseline():
    out=[match(k,old(k,'v15'),old(k)) for k in DEV]
    tab('120例指令变化',out)
    table=cross_panel()
    past=history()
    data=dict(splits=table,prior={str(k):v for k,v in past.items()},hard=[r for r in out if r['k'] in HARD])
    save(OUT/'prior.json',data)
    return data
def current():
    meta=load(RAW/'meta.json')
    spec=load(ROOT/'protocol.json')
    check(spec==protocol() and digest(spec)==meta['spec'] and meta['cpus']==96 and meta['base']['identity']['physics']['sha256']==load(R/'protocol.json')['archived_physics'],'inventory')
    receipt=load(RAW/'receipt.json')
    rec=receipt['records']
    check(len(rec)==len(jobs())==len(list((RAW/'flights').glob('*/*.json.gz'))) and
          set((a,b)for a,b,*_ in rec)==set(jobs()) and receipt['key']==digest(meta),'coverage')
    p=load(R/'policies/final.json')
    check(pc.verify_policy(p,cfg=c.CFG)['sha256']==FINAL,'policy identity')
    base={k:old(k)for k in DEV}
    table=[];traces=[]
    for m,k,hit,category,dd,dv,sec,pid,h in sorted(rec):
        f=RAW/'flights'/m/f'{k}.json.gz'
        check(file_sha256(f)==h,'file drift')
        z=load(f);d=z['data']; r=check_flight(d,m,k,p)
        check(z['digest']==digest(d) and z['case']==CASES[k] and z['policy']==FINAL and z['method']==m and z['job']==receipt['key']
              and (hit,category,dd,dv,sec)==(r['hit'],r['failure_category'],r['dD_km'],r['dV_mps'],r['wall_s']),'row mismatch')
        a=base[k]
        if m=='replay':equivalent(d,a)
        item=stats(r,k,m)
        item.update(match(k,a,d))
        item['sha']=h
        item['trajectory_sha']=digest(d['steps'])
        table.append(item)
        if k in HARD:
            for t in (48,96,144,240,400-1,600,900,1200):
                if t>r['t_end']:continue
                x,y=a['steps'][t//3-1],d['steps'][t//3-1]
                traces.append(dict(seed=k,role=m,t=t,km_gain=(y[5]-x[5])/1000,delta_v=y[3]-x[3],delta_h=y[2]-x[2]))
    tab('全部复飞',table);tab('分时差异',traces)
    return table
def summarize(table):
    data=load(OUT/'prior.json')
    w={}
    for m in WIDE:
        rows={r['k']:r for r in table if r['role']==m}
        roster=[dict(r,seed=k,case_id=CASES[k]['case_id'],target_range_km=r['goal_km'],target_speed_mps=r['goal_mps'],physical_violation=r['physical']) for k,r in sorted(rows.items())]
        w[m]=paired([old(r['seed'])['row']for r in roster],roster,201+WIDE.index(m))
        w[m].update(hits=sum(r['hit'] for r in roster),fail=sum(r['failed']for r in roster),violation=sum(r['physical']for r in roster))
    summaries=[]
    for k in HARD+OTHER:
        old0=old(k,'v15')['row'];old1=old(k)['row']
        g=[r for r in table if r['k']==k]
        ref=stats(old1,k,'ARS')
        complete=[x for x in g if not x['failed']]+[ref]
        best=min(complete,key=key)
        goodv=[x for x in complete if abs(x['dV_mps'])<=25.]
        far=max(complete,key=lambda x:x['dD_km'])
        bestv=max(goodv,key=lambda x:x['dD_km']) if goodv else None
        hits=[r['role']for r in g if r['hit']]
        dct=dict(k=k,group='9' if k in HARD else '10',v15_dD=old0['dD_km'],v15_dV=old0['dV_mps'],
                 final_dD=old1['dD_km'],final_dV=old1['dV_mps'],n=len(g),trajectories=len(set(x['trajectory_sha']for x in g)),
                 n_hit=len(hits),witness=' '.join(hits),previous=' '.join(data['prior'][str(k)]),
                 best=best['role'],best_dD=best['dD_km'],best_dV=best['dV_mps'],best_margin=best['margin'],max_D=far['dD_km'],
                 max_D_method=far['role'],max_D_dV=far['dV_mps'],max_D_speed_ok=None if not bestv else bestv['dD_km'],
                 max_D_speed_ok_method=None if not bestv else bestv['role'],min_Linf=best['score'])
        for m in ('startW','startR','startRW','zeroW','maxR','hi'):
            x=next((r for r in g if r['role']==m),None)
            for col in ('dD_km','dV_mps'):dct[m+'_'+col]=None if x is None else x[col]
        summaries.append(dct)
    tab('19例检索结果',summaries)
    s=dict(methods=w,all19=summaries,job=load(RAW/'meta.json')['job'],replayed=9,
           seconds=load(RAW/'receipt.json')['elapsed'],workers=load(RAW/'receipt.json')['workers'],
           categories=dict(Counter(r['category'] for r in table)),n=len(table),physical=sum(r['physical']for r in table))
    save(OUT/'review.json',s)
    print(s['categories'])
    for m,z in w.items():print(m,z['hits'],z['gained'],z['lost'])
    for r in summaries:print(r['k'],r['trajectories'],r['n_hit'],r['best'],round(r['best_dD'],3),round(r['best_dV'],3))
if __name__=='__main__':
    if sys.argv[1]=='baseline':
        p=baseline()
        print(p['prior'],p['splits'])
    else:summarize(current())
