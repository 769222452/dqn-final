"""Slurm elapsed time vs worker-loop time. Charged currency is not inferred."""
from results76 import *
from datetime import datetime
def budget(account,stages):
    rows={}
    for line in (STORE/account).read_text(encoding='utf8').splitlines():
        job,state,begin,end,elapsed,cpus,core,exitcode=line.split('|')
        check(job.isdecimal()and job not in rows and cpus=='48'and state=='COMPLETED'and exitcode=='0:0','allocation')
        parts=elapsed.split(':')
        check(len(parts)==3,'invalid time')
        sec=sum(w*int(s)for w,s in zip((3600,60,1),parts))
        check(sec>0 and sec*int(cpus)==int(core)and
              abs((datetime.fromisoformat(end)-datetime.fromisoformat(begin)).total_seconds()-sec)<=1,'aggregate')
        rows[job]=dict(job=job,state=state,start_local=begin,end_local=end,wall_s=sec,cores=int(cpus),core_s=int(core),core_h=int(core)/3600)
    costs=[]
    for n in stages:
        s,d=bundle(n)
        with tarfile.open(STORE/(d['key']+'_receipts.tar'))as z:
            c=json.load(z.extractfile('result/complete.json'))
        h=rows.pop(c['job'])
        check(0<c['elapsed']<=h['wall_s']+1 and len(c['workers'])==48 and c['total']==d['n'],'workers')
        costs.append(dict(phase=n,**h,groups=len(s['tasks']),arms=','.join(s['arms']),flights=d['n'],simulation_loop_s=c['elapsed'],
                    per_hour_including_setup=3600*d['n']/h['wall_s'],raw_bytes=c['raw_bytes'],location=d['key']+'/raw/'+c['uid'][:20],
                    digest=c['records']))
    check(not rows,'unknown job')
    r=ROOT/'accounting'
    atom(r/account,(STORE/account).read_bytes())
    table(r/'slurm.csv',costs)
    print('flights',sum(u['flights']for u in costs),'wall seconds, excluding queues',sum(u['wall_s'] for u in costs),
          'allocated core hours',sum(u['core_s']for u in costs)/3600,'bytes',sum(u['raw_bytes']for u in costs))
if __name__=='__main__':budget(sys.argv[1],sys.argv[2:])
