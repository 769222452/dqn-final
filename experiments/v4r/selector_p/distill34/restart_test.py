"""Test resume against ordinary full trajectories. All comparisons include exact simulator state digests."""
from bench import *
from student34 import fly,identical,first_change,validate,no_change
import population
from dataclasses import fields
import argparse

def pulse_at(i):
    def apply(hist,q):
        if q.tick!=i:return q.student,None
        a=list(q.student)
        a[5]=q.lower[5] if a[5]>(q.lower[5]+q.upper[5])/2 else q.upper[5]
        return a,'unit_pulse'
    return apply

def test_case(uid,x,i):
    v,_,_,_=runtime()
    def make():
        bank={48*i:None}
        u=fly(x,capture=bank)
        check(bank[i*48] is not None,'not exposed')
        plain=ref(x,'I')
        identical(u,plain)
        resumed=fly(x,resume=bank[i*48])
        identical(u,resumed)
        direct=fly(x,pulse_at(i))
        alternate=fly(x,pulse_at(i),resume=bank[i*48])
        identical(direct,alternate)
        check(first_change(u,direct)['plan_s']==i*48 and first_change(u,resumed)['adv'] is None,'branch')
        tr=bank[i*48][0]['chain_state']['transition']
        u.update(plain=plain,resumed=resumed,direct=direct,alternate=alternate,active=bool(tr.active(i*48)))
        return u
    def audit(u):
        ref(x,'I',u['plain'])
        validate(x,no_change,u)
        validate(x,no_change,u['resumed'])
        identical(u,u['plain'])
        identical(u,u['resumed'])
        for k in ('direct','alternate'):validate(x,pulse_at(i),u[k])
        identical(u['direct'],u['alternate'])
        diff=first_change(u,u['direct'])
        check(diff['plan_s']==i*48,'bad pulse')
        return diff
    key=x['seed']+'_check'+str(i)
    r=record(uid,key,x,'restart',make,audit)
    u=unpack(uid,key,r['sha'])
    return dict(**r,active=u['active'],effect=audit(u))

def run(smoke=False):
    # The 8 s transition starting at a 12 s request may cross a decision if initiated on a delayed execution.
    rows=population.cases('historical')
    if smoke:jobs=[(rows[0],17)]
    else:
        id0,records=verified('historical')
        jobs=[]
        for x in rows:
            key=x['seed']+'_I'
            a=unpack(id0,key,records[key]['sha'])['data']['execution']
            for j,e in enumerate(a):
                if j and j%16==15 and e['source']!=e['target'] and e['end']<1200:
                    jobs.append((x,(j+1)//16))
                    break
            if len(jobs)==2:break
        print('possibly active',len(jobs))
        exclude={x['seed'] for x,_ in jobs}
        jobs.extend((x,i) for x,i in zip([r for r in rows if r['seed'] not in exclude],[1,12,16,19,24][:5-len(jobs)]))
    root='restart_smoke' if smoke else 'restart'
    plan=dict(binding=buildid(),files={k:sha((D/k).read_bytes()) for k in ('student34.py','restart_test.py')},jobs=jobs)
    pool_run(root,plan,test_case,jobs,len(jobs))
    print('test:',[(r['key'],r['active'],r['effect']['physical_s']) for r in verified(root,True)[1].values()])
if __name__=='__main__':
    run('--one' in sys.argv)
