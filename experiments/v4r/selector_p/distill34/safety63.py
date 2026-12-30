"""Report original, teacher and candidate safety outcomes from sealed paired trajectories.

The primary risk summaries are over all tasks, never just the successful runs.
Minimum margins are the original trajectory statistics. q_peak is in kPa.
This is a read-only postmortem and never creates any policy, labels or training set.
"""
from pathlib import Path
from collections import Counter
import math
from bench import D,read,readt,sha,table,save,verified,check,unpack,row
from student34 import first_change
import argparse

DEST=D/'reports'/'safety63'
BAD={'CERTIFICATION_REJECTED','EXECUTION_REJECTED'}


def evidence(f):
    r=row(f);q=f['data']['row'];e=q['evidence_stats']
    peak=e['quantity_extrema']['q_pa'][1]
    q_margin=e['minimum_margins']['dynamic_pressure']
    check(math.isfinite(peak) and math.isclose(1.-peak/80000.,q_margin,abs_tol=1.e-9),'dynamic pressure evidence')
    events=f.get('events34',[])
    return dict(**r,q_peak_kpa=peak/1000.,q_margin=q_margin,certificates=e['attempted_certificates'],
                passed=e['certificate_passes'],truth_violating_steps=e['actual_truth_violation_steps'],
                violations=' '.join(q['violated_constraints']),final_signal=q['reason'],
                intervention=events[0]['method']if events else None,trigger=events[0]['i']*48 if events else None)


def summarize(group,arm,rows):
    check(len(rows)==len({x['seed']for x in rows})>0,'empty or repeated task')
    return dict(group=group,arm=arm,n=len(rows),hit=sum(r['hit'] for r in rows),
       violations=sum(r['violation']for r in rows),rejects=sum(r['reason']in BAD for r in rows),
       early=sum(r['time']<1200 for r in rows),margin_lt_05=sum(r['margin']<.05 for r in rows),
       margin_lt_02=sum(r['margin']<.02 for r in rows),margin_lt_01=sum(r['margin']<.01 for r in rows),
       q_peak_max_kpa=max(r['q_peak_kpa']for r in rows),
       q_peak_mean_kpa=math.fsum(r['q_peak_kpa'] for r in rows)/len(rows),
       q_above_limit=sum(r['q_peak_kpa']>80. for r in rows))


def run(g):
    check(g in ('confirm','focus_confirm','archive'),'closed holdouts only')
    path=D/'reports'/('casebook59_'+g)
    proof=read(path/'receipt.json')
    check(proof['cohort']==g and proof['role']=='confirm' and
          sha((path/'cases.csv').read_bytes())==proof['files']['cases.csv'],'unverified input')
    src=verified(g);dst=verified('eval_confirm_'+g)
    check((src[0],dst[0])==(proof['source']['baseline'],proof['source']['final']),'seal')
    tasks=readt(path/'cases.csv')
    compact=[];trace=[];allrecords=[]
    for x in tasks:
        seed=x['seed'];branches={};stats={}
        for k in 'ITJ':
            uid,records=dst if k=='J'else src
            key=seed+'_'+k
            f=unpack(uid,key,records[key]['sha'])
            r=evidence(f)
            check(all(v==records[key][a] for a,v in row(f).items())and int(x[k+'_hit'])==r['hit'],'row')
            branches[k]=f;stats[k]=r
            allrecords.append(dict(seed=seed,arm=k,**r))
        if (not int(x['lost_I']) and not int(x['uncovered_T']) and
            all(r['time']==1200 and r['violation']==0 and r['reason']not in BAD for r in stats.values())):continue
        change=first_change(branches['I'],branches['J'])
        for k,f in branches.items():
            compact.append(dict(seed=seed,tile=x['tile'],class_name=x['class_name'],arm=k,**stats[k],
               first_plan_change=change['plan_s'],first_state_change=change['physical_s']))
            if not (int(x['lost_I'])or any(q['violation']for q in stats.values())):continue
            for step in f['data']['steps']:
                trace.append(dict(seed=seed,arm=k,start=step[0],end=step[1],min_margin=step[11],
                        h_m=step[2],v_mps=step[3],distance_km=step[5]/1000.,signal=step[12]))
    rows=[summarize(g,k,[u for u in allrecords if u['arm']==k])for k in 'ITJ']
    check(len(tasks)==proof['all_cases']['n'] and
          sum(r['hit']for r in allrecords if r['arm']=='J')==proof['all_cases']['hits'],'task denominator')
    out=DEST/g
    files={'summary.csv':rows,'task_margins.csv':[dict(seed=z['seed'],arm=z['arm'],hit=z['hit'],
            min_margin=z['margin'],q_peak_kpa=z['q_peak_kpa'])for z in allrecords]}
    if compact:files['exceptions.csv']=compact
    if trace:files['steps.csv']=trace
    for name,data in files.items():table(out/name,data)
    save(out/'receipt.json',dict(inputs=proof['source'],code=sha(Path(__file__).read_bytes()),
        files={name:sha((out/name).read_bytes())for name in files}))
    print(g,[(r['arm'],r['violations'],r['rejects'],r['early'],r['margin_lt_02'])for r in rows])


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('groups',nargs='+')
    for group in args.parse_args().groups:run(group)
