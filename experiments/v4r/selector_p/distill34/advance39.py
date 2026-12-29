"""Early *training* options and matched delayed control on the intact P branch.

The dispatch clock is exactly 432 s. All options, including the delayed control,
use the same feedback function at and after 576 s. The control reuses no labels.
"""
from bench import *
from learn34 import at
from response34 import variables
import population, evaluate34, student34, branch34, improve37, compare34, arms39
import argparse
SOURCES=('advance39','improve37','branch34','student34','population','response34',
         'energy35','coast37','improve36','response35','options34','learn34','arms39')
START=9
A_MAX=.60
# The second coordinate is a pressure-ratio request. None leaves the proposed
# pressure untouched. A null interval waits for the common continuation.
SCHEDULE={'lead_high':(9,12,.95),'lead_medium':(9,12,.80),'lead_keep':(9,12,None),
          'lead_one':(11,12,.95),'lead_first':(9,10,.95),'lead_plain':(12,12,None)}
ARMS=tuple(SCHEDULE)
def eligible(p):
    check(p.tick==START,'lead dispatch clock')
    return bool(variables(p.obs)[1]<=A_MAX)

def program(name,aux):
    start,stop,pressure=SCHEDULE[name]
    # The common tail is deliberately exposed for *all* lead options, including
    # if their changed state would not open the standalone 576 s menu.
    co=np.asarray(aux['coast']['coef'])
    b=np.asarray(aux['one']['beta'])
    def act(hist,p):
        if p.tick<START:return p.student,None
        if p.tick==START:check(eligible(p),'not eligible for a lead option')
        y=list(p.student)
        if start<=p.tick<stop:
            y[4]=improve37.band(p,4,0.)
            if pressure is not None:y[1]=improve37.band(p,1,pressure)
        elif p.tick>=12:
            r,w=improve37.first_moment(p,co,b,'catch')
            j=1 if p.tick<=16 else 2
            y[j]=improve37.band(p,j,r)
            y[j+3]=improve37.band(p,j+3,w)
            if p.tick==16:
                y[2]=improve37.band(p,2,.95)
                y[5]=improve37.band(p,5,0.)
        return y,name
    return act

def design(g,save_coverage=False):
    check(g in population.LEARN,'training only')
    uid,rs=compare34.source(g)
    pool=[];log=[]
    for x in population.cases(g):
        s=x['seed'];k=s+'_I'
        a=unpack(uid,k,rs[k]['sha'])['decisions']
        status='NOT_REACHED';amount=None
        if len(a)>START:
            p=at(a[START])
            ok=eligible(p)
            if ok:pool.append(x)
            amount=variables(p.obs)[1]
            status='ELIGIBLE' if ok else 'OUTSIDE'
        log.append(dict(seed=s,tile=x['tile'],status=status,a=amount))
    if save_coverage:table(D/'reports'/('advance_'+g)/'coverage.csv',log)
    check(len(pool)>0 and len({x['seed']for x in pool})==len(pool),'lead coverage')
    return dict(binding=buildid(),group=g,reference=uid,clock=48,entry=START,module='advance39',
                tasks=pool,programs={x['seed']:list(ARMS)for x in pool},
                aux=improve37.material(),files=evaluate34.codebook(SOURCES))

@lru_cache(3)
def bound(g,uid):
    plan=read(D/'runs'/('advance_'+g)/'plan.json')
    check(digest(plan)==uid and plan['group']==g and plan['entry']==START and
          plan['files']==evaluate34.codebook(SOURCES) and plan['binding']==buildid(),'dispatch drift')
    return plan

def sub(uid,g,x):
    p=bound(g,uid);src=branch34.fetch_student(g,x);aux=p['aux']
    check(x in p['tasks'] and p['programs'][x['seed']]==list(ARMS),'wrong task or menu')
    t0=48*START
    def generate():
        cp={t0:None}
        orig=student34.fly(x,capture=cp)
        student34.identical(src,orig)
        check(cp[t0] is not None and eligible(at(orig['decisions'][START])),'not exposed')
        trials={}
        for k in ARMS:
            check_space()
            traj=student34.fly(x,program(k,aux),resume=cp[t0])
            student34.first_change(orig,traj)
            trials[k]=traj
        orig['trials']=trials
        return orig
    key=x['seed']+'_B'
    q=record(uid,key,x,'paired_branches',generate,lambda z:None,extra=dict(module='advance39',programs=list(ARMS)))
    u=unpack(uid,key,q['sha'])
    student34.identical(src,u)
    check(set(u['trials'])==set(ARMS),'incomplete panel')
    meta={}
    for k in ARMS:
        z=u['trials'][k]
        student34.validate(x,program(k,aux),z)
        check(z['restart_s']==t0 and u['decisions'][START]['state_sha256']==z['decisions'][START]['state_sha256'],
              'checkpoint drift')
        e=student34.first_change(u,z)
        check(e['plan_s'] is None or e['plan_s']>=SCHEDULE[k][0]*48,'premature dispatch')
        meta[k]=dict(status='MEASURED' if e['adv'] is not None else 'UNCHANGED',**row(z),**e)
    return dict(**q,trials=meta)

def compare(g):
    uid,rr=verified('advance_'+g,True)
    ground,ref=verified('ramp_'+g,True)
    plan=read(D/'runs'/('advance_'+g)/'plan.json')
    check(plan==design(g),'wrong training partition')
    controls=[];results=[]
    for x in plan['tasks']:
        key=x['seed']+'_B';r=rr[key]
        v=r['trials']['lead_plain']
        # The two starts are independent checkpoint restores of the same continuation.
        joint=int(key in ref)
        if joint:
            z=unpack(uid,key,r['sha'])['trials']['lead_plain']
            q=unpack(ground,key,ref[key]['sha'])['trials']['catch']
            student34.identical(z,q)
        for a in ARMS:
            w=r['trials'][a]
            controls.append(dict(seed=x['seed'],tile=x['tile'],same_catch=joint,
                program=a,I=r['hit'],plain=v['hit'],J=w['hit'],G=w['G']-v['G'],gain=int(w['hit']>v['hit']),
                loss=int(w['hit']<v['hit']),d=w['d'],v=w['v'],fail=w['reason']))
    for a in ARMS:
        s=[p for p in controls if p['program']==a]
        results.append(dict(program=a,n=len(s),**{k:sum(q[k] for q in s)
                        for k in ('I','same_catch','plain','J','gain','loss','G')}))
    out=D/'reports'/('advance_'+g)
    table(out/'same_tail.csv',controls)
    table(out/'earlier_than_576.csv',results)
    save(out/'audit.json',dict(panel=uid,matched=ground,verified=sum(p['same_catch']for p in controls)//len(ARMS)))
    print('Matched 576 s, gains, losses')
    for r in results:print(*(r[k]for k in ('program','n','same_catch','plain','J','gain','loss')))

def launch(g,n=5):
    p=design(g,True);key='advance_'+g
    pool_run(key,p,sub,[(g,x)for x in p['tasks']],n)
    branch34.report(key)
    arms39.report(g,'advance')
    compare(g)
if __name__=='__main__':
    cmd=argparse.ArgumentParser()
    cmd.add_argument('group',choices=population.LEARN)
    cmd.add_argument('--workers',type=int,default=5)
    cmd.add_argument('--report',action='store_true')
    a=cmd.parse_args()
    if a.report:compare(a.group)
    else:launch(a.group,a.workers)
