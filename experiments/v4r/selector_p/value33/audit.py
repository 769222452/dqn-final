"""Verify P identities, branch histories and action alignment before fitting any model."""
import math,csv,io,json
from pilot import D,B,MATCH,lock,enc,save,read,unpack,path,check,sha,ARMS,design
TIMES=(1,12,17)
def table(name,rows):
    fp=io.StringIO()
    w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    save(D/name,fp.getvalue().encode('utf-8-sig'))
def info(row):
    d,s=row['dD_km'],row['dV_mps']
    check(all(math.isfinite(row[k]) for k in ('G','dD_km','dV_mps','min_margin')),'bad number')
    ok=row['reason']=='END' and row['t_end']==1200 and abs(d)<=5 and abs(s)<=25
    check(ok==row['hit'],'hit')
    group=('edge' if max(abs(d)/5,abs(s)/25)>=.8 else 'inside') if ok else (
        'stopped' if row['reason']!='END' else 'short' if d< -5 else 'long' if d>5 else 'speed')
    return dict(d=d,v=s,hit=int(ok),group=group,g=row['G'],physical=int(row['physical_violation']),
                margin=row['min_margin'],reason=row['failure_category'],switches=row['n_switches'])
def archive():
    root=MATCH/'selector32'/'sel32_786e3ff009c50f'/'cloud/result'
    stamp=read(root/'identity.json')
    seal=read(root/'complete.json')
    cfg=lock.verify_profile()
    check(stamp['id']==sha(enc(stamp['binding']))==seal['id']==cfg['reference_id'],'historical identity')
    check(sha(enc(read(B/'evidence/pre32.json')))==stamp['binding']['selector'],'historical cases')
    refs={}
    for x in read(B/'evidence/pre32.json')['cases']:
        if x['panel']=='debug4':continue
        s=x['seed']
        key='records/'+s+'/P.gz'
        check(sha((root/key).read_bytes())==seal['files'][key],'wrong archived record')
        a=unpack(root/key)
        b=a['stamp']
        check(s not in refs and b['uid']==seal['id'] and b['key']==s+'/P' and b['mode']=='protect_opening'
              and b['eps']==.01 and b['case']['case_id']==x['task'] and x['split']=='fit','archive scope')
        row=a['data']['row']
        check(str(row['seed'])==s and row['controller']['policy_sha256']==cfg['model'],'actor')
        refs[s]=(x,a)
    check(len(refs)==120,'archive incomplete')
    return refs
def baseline(x,u):
    row=info(u['data']['row'])
    return [dict(seed=x['seed'],tile=x['tile'],i=i,obs=z['obs'],base=z['action'],**row)
            for i,z in enumerate(u['decisions']) if i in TIMES]
def history():
    past=archive()
    rows=[]
    for s,(x,u) in past.items():
        d=u['data']
        row=dict(seed=s,tile=x['tile'],panel=x['panel'],**info(d['row']))
        req=d['requests']
        if len(req)>68:
            row.update(r2=req[60]['retained'][1],cap720=req[60]['capped'][1],
                       caps=sum(q['capped'][1]<q['retained'][1] for q in req[60:64]),
                       w720=req[60]['requested_w'],w816=req[68]['requested_w'])
        for z in baseline(x,u):
            o=z['obs']
            row.update({k+str(z['i']*48):v for k,v in [('rawD',100*o[13]),('rawV',100*o[14]),('valid',o[18])]})
        rows.append(row)
    table('history120.csv',rows)
    return past
def signed(x):
    return 1 if x>1e-10 else -1 if x< -1e-10 else 0
def receipts():
    a={}
    for line in (D/'progress.jsonl').read_bytes().splitlines():
        s,k,t,h=json.loads(line)
        check(a.get((s,k),h)==h,'receipt changed')
        a[s,k]=h
    return a
def load_case(q,uid,runtime,proof):
    x=q['x'];s=x['seed']
    v,m,n,backend=runtime
    v.QUERY['Q17']=17
    teacher=v.c.teacher_model()['sha256']
    check(teacher==v.D['teacher'],'teacher')
    records={}
    for tag,i in ARMS.items():
        p=path(s,tag)
        check(sha(p.read_bytes())==proof[s,tag],'corrupt receipt')
        u=unpack(p)
        check(u['stamp']==dict(uid=uid,case=v.case_of(x),backend=backend,tag=tag,teacher=teacher),'identity drift')
        check(v.QUERY.get(tag)==i,'tag')
        v.verify(u,x,tag,None)
        m.check_map(u['data'],'six',v.c.CFG['actions'])
        records[tag]=u
    ref=records['I']
    r=info(ref['data']['row'])
    alt=[]
    for tag,i in list(ARMS.items())[1:]:
        z=records[tag]
        check(z['labels']==records['Q17']['labels'][:len(z['labels'])],'different teacher prefixes')
        pair=v.paired(x,ref,z,i)
        row=info(z['data']['row'])
        first=v.rr._first(ref['data']['execution'],z['data']['execution'],('committed','source','target','certified_cl'))
        pair.update(i=i,tag=tag,origin=q['source'],before=r,after=row,clock_s=i*48,
                    reached=len(ref['decisions'])>i,act_s=None if first is None else 3*first,
                    opening=v.pol.applies(v.D,ref['decisions'][0]['obs']))
        check(not pair['observed'] or (pair['adv']==row['g']-r['g'] and math.isfinite(pair['adv'])),'return')
        alt.append(pair)
    n.assert_clean()
    return ref,alt
def collect(limit=None,follow=False):
    import time
    deadline=time.monotonic()+600
    plan=read(D/'protocol.json')
    check(plan==design(),'protocol drift')
    past=history()
    checks=receipts()
    rt=lock.runtime()
    labels=[];pool=[];seen=set();cases=[]
    for q in plan['tasks'][:limit]:
        x=q['x'];s=x['seed']
        if follow:
            while not all((s,k) in checks for k in ARMS):
                check(time.monotonic()<deadline,'missing flight records')
                time.sleep(3)
                checks=receipts()
        a,pairs=load_case(q,sha(enc(plan)),rt,checks)
        check(s not in seen,'duplicate case')
        seen.add(s)
        labels+=pairs
        pool+=baseline(x,a)
        y=dict(seed=s,tile=x['tile'],origin=q['source'],opening=pairs[0]['opening'],**pairs[0]['before'])
        y.update(repeats=s in past,old_command_match=None,old_dD_gap=None,old_dV_gap=None)
        if s in past:
            data=past[s][1]['data']
            y.update(old_command_match=data['execution']==a['data']['execution'],
                     old_dD_gap=y['d']-data['row']['dD_km'],old_dV_gap=y['v']-data['row']['dV_mps'])
        cases.append(y)
        if follow:print('verified case',len(cases),s,flush=True)
    if limit is not None:return labels
    check(len(labels)==84 and set(checks)=={(s,k) for s in seen for k in ARMS},'incomplete pilot')
    for s,(x,u) in past.items():
        if s not in seen:pool+=baseline(x,u)
    check(len({r['seed'] for r in pool})==132 and len({(r['seed'],r['i']) for r in pool})==len(pool),'baseline overlap')
    save(D/'labels.json',enc(labels))
    save(D/'endpoint_pool.json',enc(pool))
    table('baseline.csv',cases)
    rows=[]
    for a in labels:
        b=a['before'];c=a['after'];t=a['act_s']
        rows.append(dict(seed=a['seed'],tile=a['tile'],origin=a['origin'],group=b['group'],clock=a['clock_s'],
           status=a['status'],qualification=a['qualification'],adv=a['adv'],before=b['hit'],after=c['hit'],
           delta_hit=c['hit']-b['hit'],d0=b['d'],v0=b['v'],d1=c['d'],v1=c['v'],g0=b['g'],g1=c['g'],
           physical=c['physical'],margin=c['margin'],reason=c['reason'],request=a['request_s'],act=t,
           delayed=int(t is not None and t>=a['clock_s']+48),trajectory_step=a['trajectory_step'],
           switches=c['switches'],opening=a['opening']))
    table('paired.csv',rows)
    print('verified',len(checks),'flights',len(labels),'pairs',len(pool),'observations')
if __name__=='__main__':collect()
