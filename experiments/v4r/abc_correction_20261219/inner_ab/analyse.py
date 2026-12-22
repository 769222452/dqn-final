"""Recompute the matched local results from verified cases and the stopped cloud archive."""
from pathlib import Path
import csv, gzip, hashlib, json, os, sys, tarfile, statistics as st
from datetime import datetime
from collections import Counter, defaultdict
import numpy as np
HERE=Path(__file__).resolve().parent
HOME=Path(os.environ.get('INNER_OUT', HERE))
P=HOME/'paired'
REF=HOME.parent
if not (REF/'stopped_39759874.csv').exists():REF=HOME
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def unpack(buf):
    z=json.loads(gzip.decompress(buf))
    assert sha(json.dumps(z['data'],ensure_ascii=False,allow_nan=False,separators=(',',':'),sort_keys=True).encode())==z['sha256']
    return z
def csvout(file,rows):
    with file.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ci(q):
    rng=np.random.default_rng(20261222)
    groups=defaultdict(list)
    for x,delta in q:groups[x].append(delta)
    assert len(groups)==60 and all(len(x)==2 for x in groups.values())
    delta=np.array([st.mean(v) for v in groups.values()])
    raw=rng.choice(delta,size=(10000,60),replace=True).mean(1)
    return list(map(float,np.quantile(raw,[.025,.975])*100))
def report():
    assert sys.flags.optimize==0
    conf=read(P/'meta.json'); done=read(P/'done.json')
    assert sha((P/'meta.json').read_bytes())==done['identity']
    assert sha((HERE/'inner.py').read_bytes())==conf['impl_sha256']
    assert sha((HERE/'batch.py').read_bytes())==conf['driver_sha256']
    assert conf['panel']==sha((P/'cases.json').read_bytes())
    assert sha((REF/'stopped_39759874.csv').read_bytes())==conf['reference_csv']
    stp=read(REF/'stopped_39759874.json')
    arc=REF/stp['archive']
    assert stp['archive_sha256']==sha(arc.read_bytes())=='0a768751adaeacc19e192a84ee4ceec759350067cf377c67594b8fae77eec51c'
    cases=read(P/'cases.json')['panels']['witness']
    ids={r['case_id']:i for i,r in enumerate(cases)}
    goals={(t['D'],t['V']):t['key'] for t in read(P/'cases.json')['targets']}
    assert len(ids)==120 and len(goals)==30
    stress=set(conf['teacher_stress'])
    refs={(x['role'],x['case_id']):x for x in csv.DictReader((REF/'stopped_39759874.csv').open(encoding='utf-8-sig'))}
    assert stress=={ids[k] for (role,k),r in refs.items() if role=='teacher' and r['failure_category'] in ['CERTIFICATION_REJECTED','PHYSICAL_CONSTRAINT_VIOLATION']}
    events=[json.loads(l) for l in (P/'events.jsonl').read_bytes().splitlines()]
    assert events[-1]['phase']=='complete' and len(done['records'])==402
    assert conf['tasks']==[[z['role'],z['i'],z['arm']] for z in done['records']]
    dt=(datetime.fromisoformat(events[-1]['utc'])-datetime.fromisoformat(events[0]['utc'])).total_seconds()
    receipts={(z['role'],z['i'],z['arm']):z for z in done['records']}
    assert len(receipts)==402 and len(stress)==12
    assert set(receipts)=={(role,i,arm) for role,indices in [('v8',range(120)),('teacher',stress)] for i in indices for arm in 'BCD'}|{('v8',i,'A') for i in conf['case_order'][::20]}
    cloud={}
    with tarfile.open(arc) as f:
        for m in f:
            if not m.isfile() or '/records/' not in m.name:continue
            role={'frozen_v8':'v8','round_00':'teacher'}.get(m.name.split('/')[-3])
            if not role:continue
            k=m.name.rsplit('/',1)[-1].removesuffix('.json.gz')
            i=ids[k]
            if role=='teacher' and i not in stress:continue
            raw=f.extractfile(m).read()
            assert sha(raw)==refs[role,k]['record_sha256']
            cloud[role,i]=unpack(raw)['data']
    assert len(cloud)==132
    def flight(role,i,a):
        if a=='A':return cloud[role,i]
        if a=='local_A':a='A'
        q=P/role/a/(cases[i]['case_id']+'.json.gz')
        by=q.read_bytes()
        assert sha(by)==receipts[role,i,a]['sha']
        z=unpack(by);assert z['identity']==done['identity']
        d=z['data']; r=d['row']
        assert d['case']==cases[i] and r['arm']==a and r['role']==role
        assert r['policy']==(conf['policy'] if role=='v8' else conf['teacher'])
        assert r['true_solver']==(a=='A') and r['post']==(a!='D')
        assert r['inner']==('PhysicalBaseline' if a in 'CD' else 'SurrogateController')
        last=-999;dst=src=d['start_index'];n=0
        for j,u in enumerate(d['trace']):
            t=j*3; ex=d['execution'][j]
            assert ex['committed'] and ex['t']==t and ex['end']==t+3
            assert (u['w'] or 0)==ex['requested_w']==d['requests'][j//4]['requested_w']
            assert u['locked']==(t<last+8)
            if not u['locked']:
                src=dst
                if u['picked'] is not None and u['picked']!=dst:
                    last=t;dst=u['picked'];n+=1
            assert u['start']==(t==last) and dst==u['dst'] and src==u['src'] and n==ex['switches']
            assert u['f0']==min(1,(t-last)/8) and u['f1']==min(1,(t+3-last)/8)
            assert 0<=u['feasible']<=2091 and 0<=u['dst']<2091
            assert u['selection'] in ('MIN_CD_AT_CL','DRAG_LEVEL_AT_CL',None)
            assert len(u['alpha'])==6 and all(np.isfinite(u['alpha']))
            assert (u['correction'] is None)==(a=='D') or u['channel']=='TRUE_DUAL_OCP_ON_DEMAND'
        assert n==r['n_switches'] and len(d['trace'])==r['evidence_stats']['committed_steps']
        return d
    def collect(d,role,i,arm):
        r=d['row'];c=cases[i];s=r['evidence_stats'];tr=d.get('trace')
        assert r['case_id']==c['case_id'] and r['level']=='L2' and (r['target_range_km'],r['target_speed_mps'])==(c['target']['range_km'],c['target']['speed_mps'])
        assert r['hit']==(r['failure_category']=='COMPLETED_HIT')==(r['feasible'] and r['reason']=='END' and r['t_end']==1200 and abs(r['dD_km'])<=5 and abs(r['dV_mps'])<=25 and not r['physical_violation'])
        assert r['physical_violation']==bool(s['actual_truth_violation_steps'])
        assert r['failure_category'] in ('COMPLETED_HIT','COMPLETED_MISS','PHYSICAL_CONSTRAINT_VIOLATION','CERTIFICATION_REJECTED','AERODYNAMIC_MODEL_DOMAIN_EXIT','EXECUTION_REJECTED')
        if arm=='A':assert r['controller'].get('policy_sha256' if role=='v8' else 'teacher_sha256')==(conf['policy'] if role=='v8' else conf['teacher'])
        calls=sum(s['oracle_solver_calls'].values())
        if arm in 'BCD':assert calls==0
        if role=='v8' and arm=='A':assert r['controller']['morph'] and not calls
        rec=dict(actor=role,arm=arm,i=i,scenario=c['scenario']['seed'],target_key=goals[r['target_range_km'],r['target_speed_mps']],stress=i in stress,**{k:r[k] for k in ('case_id','target_range_km','target_speed_mps','hit','failure_category','reason','physical_violation','t_end','G','range_km','V_end','h_end','dD_km','dV_mps','min_margin','n_switches','wall_s')},
                 committed=s['committed_steps'],solver_calls=calls,attempted_certificates=s['attempted_certificates'],mach_min=s['quantity_extrema']['Mach'][0],h_min=s['quantity_extrema']['h_m'][0],violations=','.join(r['violated_constraints']),certification_reasons=json.dumps(s['certification_reasons'],sort_keys=True),
                 lock_steps=sum(t['locked'] for t in tr) if tr else None,blocked_choices=sum(t['locked'] and t['picked'] not in (None,t['dst']) for t in tr) if tr else None,
                 cl_mae=st.mean(abs(t['cl_actual']-t['cl']) for t in tr) if tr else None,
                 different_geometry=None,changed_plan=None,changed_endpoint=None,corrections=None if not tr else sum(t['correction'] not in (None,'NETWORK_PLAN_ALREADY_SAFE') for t in tr))
        return rec
    rows=[];checks=[];targets=defaultdict(set);all_level=defaultdict(Counter)
    for role,indices in [('v8',range(120)),('teacher',sorted(stress))]:
        for i in indices:
            local=['local_A'] if (role,i,'A') in receipts else []
            fm={a:flight(role,i,a) for a in list('ABCD')+local}
            for a,d in fm.items():
                row=collect(d,role,i,a)
                for u in d.get('trace',[]):
                    targets[role,a].add(u['dst']);all_level[role,a][str(u['w'] or 0)]+=1
                if a in ['C','D','local_A']:
                    ref=fm['B']
                    row['different_geometry']=any(x['dst']!=y['dst'] for x,y in zip(d['trace'],ref['trace']))
                    row['changed_plan']=any(x['action']!=y['action'] for x,y in zip(d['requests'],ref['requests']))
                    row['changed_endpoint']=abs(d['row']['range_km']-ref['row']['range_km'])>1e-6 or abs(d['row']['V_end']-ref['row']['V_end'])>1e-6
                rows.append(row)
            a,b=fm['A'],fm['B']
            checks.append(dict(role=role,i=i,case_id=cases[i]['case_id'],same_hit=a['row']['hit']==b['row']['hit'],same_category=a['row']['failure_category']==b['row']['failure_category'],
                same_execution=[(e['target'],e['source'],e['requested_w'],e['certified_index']) for e in a['execution']]==[(e['target'],e['source'],e['requested_w'],e['certified_index']) for e in b['execution']],
                shift_km=b['row']['range_km']-a['row']['range_km'],shift_mps=b['row']['V_end']-a['row']['V_end']))
    def stats(q):
        full=[r for r in q if r['failure_category'].startswith('COMPLETED_')]
        hist=Counter(r['failure_category'] for r in q)
        return dict(n=len(q),hits=sum(r['hit'] for r in q),failures=sum(not r['hit'] for r in q),statuses=dict(hist),G=st.mean(r['G'] for r in q),switches=st.mean(r['n_switches'] for r in q),any_switch=sum(r['n_switches']>0 for r in q),full=len(full),
                    D_mae=st.mean(abs(r['dD_km']) for r in full) if full else None,V_mae=st.mean(abs(r['dV_mps']) for r in full) if full else None,
                    p50=st.median(r['wall_s'] for r in q),p95=float(np.quantile([r['wall_s'] for r in q],.95)),wall_sum=sum(r['wall_s'] for r in q),solver_calls=sum(r['solver_calls'] for r in q),committed=sum(r['committed'] for r in q),cl_mae=st.mean(r['cl_mae'] for r in q) if all(r['cl_mae'] is not None for r in q) else None,
                    **{key:sum((r[key] or 0) for r in q) for key in ['different_geometry','changed_plan','changed_endpoint','lock_steps','blocked_choices','corrections']})
    summary=dict(elapsed=dt,n_local=len(receipts),version=done['identity'])
    goals_out=[]
    for role in ['v8','teacher']:
        d={a:[z for z in rows if z['actor']==role and z['arm']==a] for a in ['A','B','C','D','local_A']}
        res=summary[role]=dict(groups={},pairs={})
        for a,group in d.items():
            if not group:continue
            rec=res['groups'][a]=stats(group)
            if a!='A':
                rec.update(unique_target_geometries=len(targets[role,a]),levels=dict(all_level[role,a]))
            if role=='v8' and a!='local_A':
                rec['stress_hits']=sum(r['hit'] for r in group if r['stress'])
                for xy,k in sorted(goals.items()):
                    q=[v for v in group if v['target_key']==k]
                    assert len(q)==4
                    goals_out.append(dict(D_km=xy[0],V_mps=xy[1],key=k,arm=a,hits=sum(u['hit'] for u in q),n=4))
        for a,b in [('A','B'),('A','C'),('A','D'),('B','C'),('B','D'),('C','D')]:
            pairs=list(zip(d[a],d[b],strict=True))
            assert all(x['case_id']==y['case_id'] and x['scenario']==y['scenario'] for x,y in pairs)
            v=[(x['scenario'],int(y['hit'])-int(x['hit'])) for x,y in pairs]
            common=[(x,y) for x,y in pairs if x['failure_category'].startswith('COMPLETED_') and y['failure_category'].startswith('COMPLETED_')]
            diffs=dict(delta_pp=100*st.mean(w for _,w in v),gained=sum(w==1 for _,w in v),lost=sum(w==-1 for _,w in v),same_result=sum(x['failure_category']==y['failure_category'] for x,y in pairs),
                       changed_endpoints=sum(abs(x['range_km']-y['range_km'])>1e-6 or abs(x['V_end']-y['V_end'])>1e-6 for x,y in pairs),
                       ci95_pp=ci(v) if role=='v8' else None,both_completed=len(common))
            if common:
                diffs['mae_km']=[st.mean(abs(p[j]['dD_km']) for p in common) for j in range(2)]
                diffs['mae_mps']=[st.mean(abs(p[j]['dV_mps']) for p in common) for j in range(2)]
            res['pairs'][b+'-'+a]=diffs
    assert len(rows)==534
    csvout(HOME/'paired_results.csv',rows)
    csvout(HOME/'target_hits.csv',goals_out)
    csvout(HOME/'transfer_check.csv',checks)
    (HOME/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    for role in ['v8','teacher']:
        for a,o in summary[role]['groups'].items():print(role,a,o['hits'],o['statuses'],round(o['p50'],2),o.get('unique_target_geometries'))
        print(summary[role]['pairs']['D-A'])
if __name__=='__main__':report()
