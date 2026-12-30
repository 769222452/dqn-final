"""Trace every uncovered paired success in a complete audit, without trying a new actor.

This is descriptive. In particular it does not assign a causal effect to a teacher
trajectory or give a new model access to holdout states or targets.
"""
from collections import Counter
import argparse
import math
from pathlib import Path

from bench import D, read, readt, save, table, sha, check, unpack, verified, row
import population, compare34 as cp, timeprofile39 as profile, student34, evaluate34 as ev

CLOCKS=((0,576),(576,624),(624,816),(816,1008),(1008,1200))
REJECT={'EXECUTION_REJECTED','CERTIFICATION_REJECTED'}


def gaps(q):
    d,v=q['d'],q['v']
    check(all(math.isfinite(s) for s in (d,v,q['time'],q['G'])),'nonfinite')
    known=q['time']==1200 and not q['violation'] and q['reason'] in ('COMPLETED_HIT','COMPLETED_MISS')
    check(q['hit']==(known and abs(d)<=5. and abs(v)<=25.),'hit status')
    if not known:return dict(mode=q['reason'],km_beyond=None,speed_beyond=None)
    tags=[]
    if abs(d)>5.:tags.append('short' if d<0 else 'long')
    if abs(v)>25.:tags.append('slow' if v<0 else 'fast')
    return dict(mode='_'.join(tags) if tags else 'hit',km_beyond=max(0.,abs(d)-5.),
                speed_beyond=max(0.,abs(v)-25.))


def classify(row):
    i,t,j=[row[k] for k in 'ITJ']
    check(all(x['hit'] in (0,1) for x in (i,t,j)) and
          row['pair']==str(i['hit'])+str(t['hit']),'paired indicators')
    if j['hit']:return 'additional' if row['pair']=='00' else 'covered'
    return {'11':'missed_common','10':'missed_student_only','01':'missed_teacher_only',
            '00':'none_succeeded'}[row['pair']]


def analyze(case,trace):
    out=dict(seed=case['seed'],tile=case['tile'],source=case['source'],pair=case['pair'],
             direction=case['direction'],target_km=case['target_range_km'],target_mps=case['target_speed_mps'],
             class_name=classify(case),choice=trace['choice'],
             plan_s=trace['plan_s'],execution_s=trace['execute_s'],physical_s=trace['physical_s'])
    i,t,j=[case[m] for m in 'ITJ']
    out.update(lost_I=int(j['hit']<i['hit']),uncovered_T=int(j['hit']<t['hit']),
           new_unsafe=int(j['violation']>i['violation']),new_early=int(j['time']<1200<=i['time']),
           new_reject=int(j['reason']in REJECT and i['reason'] not in REJECT))
    for k in 'ITJ':
        data=case[k]
        out.update({k+'_'+q:v for q,v in {**gaps(data),**{f:data[f] for f in
               ('hit','time','d','v','G','reason','margin','violation','switch')}}.items()})
    active=out['physical_s']!=''
    if not active:
        check(i['hit']==j['hit'] and i['G']==j['G'] and (i['d'],i['v'])==(j['d'],j['v']),'unexplained outcome')
    out['path']=('no_override' if out['choice']=='I' else 'same_trajectory' if not active else 'changed_trajectory')
    return out


def rollup(rows):
    check(len(rows)==len({r['seed']for r in rows})>0,'duplicate')
    keys=('lost_I','uncovered_T','new_unsafe','new_early','new_reject')
    out={k:sum(r[k]for r in rows) for k in keys}
    out.update(n=len(rows),hits=sum(r['J_hit']for r in rows),
        misses=sum(not r['J_hit']for r in rows),
        union_gap=sum(r['lost_I']or r['uncovered_T'] for r in rows),
        retained_student=not out['lost_I'],retained_teacher=not out['uncovered_T'],
        matches_union=not(out['lost_I']or out['uncovered_T']),
        passes_retention_checks=not any(out[k] for k in keys))
    return out


def timeline(x,src,dst):
    paths={}
    s=x['seed']
    for key in 'ITJ':
        uid,records=src if key!='J' else dst
        k=s+'_'+key
        z=unpack(uid,k,records[k]['sha'])
        check(all(x[key][m]==v for m,v in row(z).items()),'endpoint mismatch')
        paths[key]=z
    diff=student34.first_change(paths['I'],paths['J'])
    steps=[]
    for t0,t1 in CLOCKS:
        z={k:profile.segment(paths[k]['data'],t0,t1) for k in paths}
        for role,p in z.items():
            rec=dict(seed=s,pair=x['pair'],role=role,t0=t0,t1=t1,valid=int(p is not None))
            rec.update({k:p[k] if p is not None else None for k in profile.FIELDS})
            steps.append(rec)
    return diff,steps


def run(group):
    check(group in population.TEST+population.DEVELOP,'bad cohort')
    name='confirm' if group in population.TEST else 'timing'
    path=D/'reports'/ev.eval_name(name,group)
    proof=read(path/'ledger44.json')
    check(proof['cohort']==group and proof['policy']==name and
          all(sha((path/k).read_bytes())==v for k,v in proof['reports'].items()),'seal')
    src=cp.source(group,False)
    dst=verified(ev.eval_name(name,group))
    check(proof['identity']['baseline']==src[0] and proof['identity']['final']==dst[0],'different data')
    xd={k[:-2]:v for k,v in dst[1].items()}
    # cp.sample uses the exact cohort order. No joins by nearest target.
    z=cp.sample(group,xd,raw=False)
    trace=readt(path/'trace.csv')
    cases=[];segments=[];exceptions=[]
    for x,q in zip(z,trace,strict=True):
        check(x['seed']==q['seed'] and x['tile']==q['tile'],'unpaired task')
        r=analyze(x,q)
        cases.append(r)
        if any(r[k] for k in ('lost_I','uncovered_T','new_unsafe','new_early','new_reject')):
            first,log=timeline(x,src,dst)
            check(all(q[k]==('' if v is None else str(v)) for k,v in first.items()),'wrong divergence')
            segments.extend(log)
            exceptions.append(r)
    totals=rollup(cases)
    controls=proof['totals']
    check(len(exceptions)==len(segments)//15 and totals['n']==controls['n'] and totals['hits']==controls['J']
          and totals['lost_I']==controls['lost_I_only']+controls['common_lost']
          and totals['uncovered_T']==controls['missed_T_only']+controls['common_lost'],'gate mismatch')
    mode_counts=[]
    for k in ('class_name','J_mode','path','choice','direction'):
        for label,a in cp.by(cases,k).items():
            mode_counts.append(dict(by=k,label=label,**rollup(a)))
    out=D/'reports'/('casebook59_'+group)
    tabs={'cases.csv':cases,'summary.csv':mode_counts}
    if exceptions:tabs.update({'exceptions.csv':exceptions,'stages.csv':segments})
    for n,records in tabs.items():table(out/n,records)
    results=dict(cohort=group,role=name,source=proof['identity'],all_cases=totals,
                 distinct_exceptions=len(exceptions),code=sha(Path(__file__).read_bytes()),
                 files={n:sha((out/n).read_bytes())for n in tabs})
    save(out/'receipt.json',results)
    print(group,totals,Counter(r['J_mode']for r in exceptions))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('groups',nargs='+',choices=population.TEST+population.DEVELOP)
    for g in cli.parse_args().groups:run(g)
