"""Post hoc independent numerical checks for two fixed primary paired comparisons.

Reads sealed trajectory bodies. Does not import the simulator or any policy or
acceptance code. The cell-wise variance estimate is descriptive sensitivity only.
"""
from collections import Counter
from statistics import variance, NormalDist
from math import comb, fsum, sqrt, isclose, isfinite, floor
from pathlib import Path
import argparse
import numpy as np
from bench import D, digest, read, readt, save, sha, check, verified, unpack, table

DEST=D/'reports/crosscheck71'
CASES={'confirm':('J','T','I'), 'attribution56':('confirm','ruletime','physical')}
BAD={'CERTIFICATION_REJECTED','EXECUTION_REJECTED'}


def design(tasks,number,grids=136):
    check(len(tasks)==len({x['seed']for x in tasks})==number*grids, 'seed')
    check(len({x['task']for x in tasks})==len({(x['target_range_km'],x['target_speed_mps'])for x in tasks})==len(tasks),'task')
    counts=Counter(t['tile'] for t in tasks)
    check(len(counts)==grids and set(counts.values())=={number},'balance')
    for x in tasks:
        check('x%dy%d'%(floor((x['target_range_km']-2187.5)/12.5),
              floor((x['target_speed_mps']-1325)/25))==x['tile'],'tile')


def audit_body(x,k,z,model,binding):
    d=z['data']
    r=d['row'];ctrl=r['controller'];e=r['evidence_stats']
    ss=d['steps'];last=ss[-1]
    check(str(r['seed'])==x['seed'] and r['case_id']==x['task'] and r['scenario_id']=='L2_'+x['seed']
          and r['level']=='L2' and r['target_range_km']==x['target_range_km']
          and r['target_speed_mps']==x['target_speed_mps'],'wrong task')
    check(ctrl['morph'] and e['oracle_attempts']==0 and e['oracle_solver_calls']==dict(pre=0,post=0),'protocol')
    if model:
        check(z['frozen_id']==model and z['restart_s']==0 and not z['labels'],'frozen model')
    if k=='T':
        check(ctrl['teacher_sha256']==binding['teacher'],'teacher')
    else:
        check(ctrl['policy_sha256']==binding['model']and 'teacher_sha256' not in ctrl,'student')
    check(all(isfinite(r[t])for t in ('t_end','range_km','V_end','G','dD_km','dV_mps','min_margin','wall_s')),'nonfinite')
    check(last[1]==r['t_end'] and last[3]==r['V_end'] and abs(last[5]/1000-r['range_km'])<1e-8,'physical record')
    check(ss[0][0]==0 and all(q[1]==v[0]for q,v in zip(ss,ss[1:])),'time')
    m=e['minimum_margins'];peak=e['quantity_extrema']['q_pa'][1]
    check(all(isfinite(v)for v in m.values()) and abs(1-peak/80000-m['dynamic_pressure'])<1e-9,'pressure')
    check(bool(e['actual_truth_violation_steps'])==r['physical_violation']==bool(r['violated_constraints']),'safety')
    a=r['range_km']-x['target_range_km']; b=r['V_end']-x['target_speed_mps']
    check(abs(r['dD_km']-a)<1e-8 and abs(r['dV_mps']-b)<1e-8,'error convention')
    ok=r['reason']=='END' and r['t_end']==1200 and not r['physical_violation'] and abs(a)<=5 and abs(b)<=25
    check(ok==r['hit']==(r['failure_category']=='COMPLETED_HIT'),'hit')
    if r['reason']=='END':
        check(r['t_end']==1200 and len(ss)==400 and e['committed_steps']==400 and
              r['failure_category']==('COMPLETED_HIT'if ok else 'COMPLETED_MISS'),'completed flight')
    return dict(hit=int(ok),G=r['G'],time=r['t_end'],unsafe=int(r['physical_violation']),
                reject=int(r['failure_category'] in BAD),code=r['failure_category'],d=a,v=b,
                q_peak_kpa=peak/1000.,wall_s=r['wall_s'],min_margin=r['min_margin'])


def paired(rows, a, b, number):
    """Within-tile resampling with a different implementation and a variance sensitivity check."""
    check(len(rows)==len({x['seed']for x in rows})>0,'duplicates')
    groups={}
    for r in rows:
        check(all(r[k]['hit']in (0,1)for k in (a,b)),'hit flag')
        groups.setdefault(r['tile'],[]).append(r[a]['hit']-r[b]['hit'])
    check(number>1 and all(len(z)==number for z in groups.values()),'per tile')
    n=len(rows)
    wins=sum(y.count(1)for y in groups.values())
    losses=sum(y.count(-1)for y in groups.values())
    net=wins-losses
    diff=net/n
    total=wins+losses
    p=min(1.0,2*sum(comb(total,j)for j in range(min(wins,losses)+1))/(1<<total))
    gen=np.random.default_rng(2026122903)
    rep=np.zeros(10000,dtype=np.int64)
    for k in sorted(groups):
        z=np.array(groups[k],dtype=np.int64)
        samples=gen.integers(number,size=(10000,number))
        rep+=np.take(z,samples).sum(axis=1)
    # Do the linear interpolation explicitly on the sorted resamples.
    def pct(j):
        i=floor(j)
        return (rep[i]+(rep[i+1]-rep[i])*(j-i))/n
    rep.sort()
    err=sqrt(fsum(number*variance(y)for y in groups.values()))/n
    width=err*NormalDist().inv_cdf(.975)
    return dict(plus=a,minus=b,n=n,win=wins,loss=losses,net=net,delta=diff,p=p,
                low=float(pct(9999*.025)),high=float(pct(9999*.975)),
                delta_G=fsum(q[a]['G']-q[b]['G']for q in rows)/n,
                stratified_se=err,sensitivity_low=diff-width,sensitivity_high=diff+width)


def compare(u,v):
    for k in ('win','loss','net','n'):
        check(u[k]==int(v[k]),k)
    for i,j in (('p','p'),('low','low'),('high','high'),('delta','rate_difference'),('delta_G','G_difference')):
        check(isclose(u[i],float(v[j]),rel_tol=1e-11,abs_tol=0. if i=='p'else 1e-12),i)


def group_roles(g,roles,rows):
    out=[]
    for k in roles:
        q=[r[k]for r in rows];n=len(q)
        s=dict(group=g,role=k,n=n,hits=sum(x['hit']for x in q),
               mean_G=fsum(x['G'] for x in q)/n,violations=sum(x['unsafe']for x in q),
               rejected=sum(x['reject']for x in q),early=sum(x['time']<1200 for x in q),
               max_q_kpa=max(x['q_peak_kpa']for x in q),margin_min=min(x['min_margin']for x in q),
               wall_s=fsum(x['wall_s']for x in q)/n)
        out.append(s)
    return out


def proof(g):
    rep=8 if g=='confirm'else 4
    plus,minus,third=roles=CASES[g]
    plan=read(D/'runs'/g/'plan.json')
    tasks=plan['tasks']
    design(tasks,rep)
    models=read(D/'attribution56/design.json')['models']
    check(models['confirm']==digest(read(D/'freeze/confirm.json')),'frozen candidate drift')
    baseline=verified(g)
    if g=='confirm':
        dest=D/'reports/eval_confirm_confirm'
        main=verified('eval_confirm_confirm')
        root=read(dest/'ledger44.json')
        refs=read(dest/'totals.json')
        check((baseline[0],main[0])==(root['identity']['baseline'],root['identity']['final']) and
               digest(refs)==root['identity']['totals'],'receipt drift')
        bycase=readt(dest/'outcomes44.csv')
        cols=root['reports']
        num=refs['comparisons']['J-T']
        registered=dict(**num,p=num['paired_p'],low=num['paired_ci'][0],high=num['paired_ci'][1])
        counts={k:dict(hits=refs['stats'][k+'_hit'],mean_G=refs['stats'][k+'_G'],
                      violations=refs['stats'][k+'_unsafe'],early=refs['stats'][k+'_early'],
                      rejected=refs['stats'][k+'_refused']+refs['stats'][k+'_other_rejected'])for k in roles}
    else:
        dest=D/'reports/attribution56'
        root=read(dest/'receipt.json')
        check(root['plan']==baseline[0] and root['records']==digest(baseline[1]) and
              plan==read(D/'attribution56/design.json') and plan['models']==models,'receipt drift')
        cols=root['files']
        flat=readt(dest/'cases.csv')
        bycase={}
        for r in flat:
            q=bycase.setdefault(r['seed'],dict(seed=r['seed'],tile=r['tile']))
            check(r['role']in roles and r['role']not in q and r['tile']==q['tile'],'role or tile')
            q[r['role']]=r['hit']
        bycase=list(bycase.values())
        counts={x['role']:x for x in readt(dest/'counts.csv')}
        registered,=[x for x in readt(dest/'contrasts.csv') if x['primary']=='True']
        check((registered['plus'],registered['minus'])==(plus,minus),'wrong contrast')
    check(all(sha((dest/k).read_bytes())==v for k,v in cols.items()),'signed tables')
    byseed={r['seed']:r for r in bycase}
    check(len(byseed)==len(tasks)==len(bycase),'case coverage')
    rows=[];exceptions=[]
    for task in tasks:
        s=task['seed']
        entry=dict(seed=s,tile=task['tile'])
        if g=='confirm':
            bodies={}
            for k in roles:
                uid,recs=main if k=='J' else baseline
                key=s+'_'+k
                bodies[k]=unpack(uid,key,recs[key]['sha'])
        else:
            key=s+'_triple'
            mainbody=unpack(baseline[0],key,baseline[1][key]['sha'])
            bodies={'confirm':mainbody,**mainbody['others56']}
            check(set(bodies)==set(roles)and sorted(mainbody['run_order'])==sorted(roles),'roles')
        for k in roles:
            model=models['confirm']if k=='J'else models.get(k)
            entry[k]=audit_body(task,k,bodies[k],model,plan['binding'])
            check(int(byseed[s][k])==entry[k]['hit']and task['tile']==byseed[s]['tile'],'wrong hit or tile')
        rows.append(entry)
        if any(entry[k]['time']<1200 or entry[k]['unsafe']or entry[k]['reject']for k in roles):
            for k in roles:exceptions.append(dict(seed=s,tile=task['tile'],role=k,**entry[k]))
    totals=group_roles(g,roles,rows)
    for q in totals:
        for k in ('hits','mean_G','violations','early','rejected'):
            check(abs(float(counts[q['role']][k])-q[k])<1e-12,'totals '+k)
    result=paired(rows,plus,minus,rep)
    compare(result,registered)
    triples=Counter(''.join(str(r[k]['hit'])for k in roles)for r in rows)
    out=DEST/g
    names={'totals.csv':totals,'patterns.csv':[dict(order='-'.join(roles),pattern=f'{i:03b}',
          n=triples[f'{i:03b}']) for i in range(8)]}
    if exceptions:names['exceptions.csv']=exceptions
    for name,records in names.items():table(out/name,records)
    save(out/'receipt.json',dict(group=g,raw=len(rows)*3,primary=result,reference=digest(root),
        code=sha(Path(__file__).read_bytes()),files={k:sha((out/k).read_bytes())for k in names}))
    print(g,result)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('group',choices=CASES)
    proof(arg.parse_args().group)
