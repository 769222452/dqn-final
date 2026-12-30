"""Reconcile the Slurm allocation rows with sealed execution logs. No job controls."""
from pathlib import Path
import csv, hashlib, json, math, statistics, sys, tarfile
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from bench import check,read,save,table,sha,D

DEST=D/'reports'/'account62'


def stats(rows):
    times=sorted(z['elapsed'] for z in rows)
    check(all(math.isfinite(v) and v>0 for v in times),'elapsed')
    q=lambda p:times[math.ceil(p*len(times))-1]
    return dict(n=len(times),min_s=min(times),median_s=statistics.median(times),p95_s=q(.95),p99_s=q(.99),
          mean_s=statistics.mean(times),max_s=max(times),sum_s=math.fsum(times))


def group_key(record,seals):
    group=record.get('group')
    if not group:
        check(set(seals)=={'extension54'},'missing group outside single-panel pilot')
        group='extension54'
    check(group in seals,'unknown group')
    return group,record['key']


def run(root,rec):
    key=rec['package']
    job=rec['job']
    check(key.isidentifier() and job.isdigit(),'key')
    path=root/(key+'_delivered.tar')
    with path.open('rb') as f:check(hashlib.file_digest(f,'sha256').hexdigest()==rec['tar'],'delivery')
    with tarfile.open(path,mode='r:')as tf:
        done=json.loads(tf.extractfile('result/complete.json').read())
        raw=tf.extractfile('result/work_'+job+'.jsonl').read()
        machine=json.loads(tf.extractfile('result/machine_'+job+'.json').read())
        check(done['job']==machine['job']==job and sha(raw)==done['log'],'identity')
        check(tf.extractfile('started-'+job+'/exit').read().strip()==b'0','nonzero')
    # Copied verbatim from the allocation-level sacct row. Do not sum step records as well.
    a=rec['allocation'].split()
    check(len(a)==6 and a[:2]==[job,'COMPLETED'] and a[5]=='0:0','state')
    h,m,s=map(int,a[2].split(':'))
    sec=3600*h+60*m+s
    cores=int(a[3])
    check(cores==48==machine['workers']==len(set(machine['cpus'])) and sec*cores==int(a[4]),'allocation')
    data=[json.loads(line) for line in raw.splitlines()]
    keys={group_key(z,done['seals']) for z in data}
    check(len(data)==done['total']==len(keys),'worklog duplicate')
    check(Counter(k for k,_ in keys)=={k:v['n']for k,v in done['seals'].items()},'panel totals')
    check(all(z['n']==i for i,z in enumerate(data,1)),'missing worklog rows')
    use=Counter(str(z['worker'])for z in data)
    check(use==done['workers'] and len(use)==48,'worker log')
    by=defaultdict(list)
    for z in data:by[z['method']].append(z)
    report=[dict(job=job,role=t,**stats(rs))for t,rs in sorted(by.items())]
    dt=done['elapsed_s']
    per=stats(data)
    out=dict(job=job,tasks=done['total'],workers=len(use),min_tasks=min(use.values()),max_tasks=max(use.values()),
        elapsed_s=dt,per_min=60*done['total']/dt,slurm_s=sec,cpu_hours_allocated=sec*cores/3600,
        task_wall_fraction=per['sum_s']/(cores*dt),median_task_s=per['median_s'],p95_task_s=per['p95_s'])
    check(sec+1>=dt>0 and 0<out['task_wall_fraction']<=1.001,'time basis')
    return out,report


if __name__=='__main__':
    data=read(DEST/'allocations.json')
    check(len({q['job']for q in data})==len(data),'duplicate allocation')
    summary=[];details=[]
    for item in data:
        entry,roles=run(Path(sys.argv[1]),item)
        summary.append(entry);details+=roles
    table(DEST/'jobs.csv',summary)
    table(DEST/'roles.csv',details)
    print(len(summary),'jobs',sum(x['tasks']for x in summary),'full trajectories',
          round(sum(x['cpu_hours_allocated']for x in summary),4),'allocated core-hours')
