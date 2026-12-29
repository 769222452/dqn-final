"""Within-task 2 by 2 diagnostic, preserving the starting window and changing one factor.

Use the original measured 576 catch and 624 light for two corners. For the
other two, restore the exact 576 state or wait on the original student to
624 before the option. Eligibility is determined at 576 s, before assignment.
"""
from bench import *
from learn34 import at
import argparse, population, branch34, arms39, improve37, improve36, student34, evaluate34 as ev, compare34
SOURCES=('clock39','student34','population','learn34','branch34','arms39','improve36',
         'improve37','coast37','response34','response35','energy35','options34')
ARMS=('light_now','catch_later')
def clock(a):
    check(a in ARMS,'clock arm')
    return {'light_now':12,'catch_later':13}[a]

def program(name,aux):
    # The decision to wait can only be made at 576. A full 624 continuation
    # never receives its terminal outcome or an unexecuted student's trajectory.
    j0=clock(name)
    co=np.asarray(aux['coast']['coef'])
    model=np.asarray(aux['one']['beta'])
    def act(hist,p):
        if p.tick<12:return p.student,None
        if p.tick==12:check(improve37.eligible(p),'exposure')
        if p.tick<j0:return p.student,name
        y=list(p.student)
        j=1 if p.tick<=16 else 2
        if name=='catch_later':r,w=improve37.first_moment(p,co,model,'catch')
        else:r,w=(y[1] if p.tick<=16 else .95),0.
        y[j]=improve37.band(p,j,r)
        y[j+3]=improve37.band(p,j+3,w)
        if p.tick==16:
            y[2]=improve37.band(p,2,.95)
            y[5]=improve37.band(p,5,0.)
        return y,name
    return act

def design(g):
    check(g in population.LEARN,'training only')
    uid,rr=compare34.source(g,False)
    tasks=improve37.coverage(g)
    prior,r=verified('ramp_'+g)
    old=read(D/'runs'/('ramp_'+g)/'plan.json')
    check(old['tasks']==tasks and old['reference']==uid and old['aux']==improve37.material()
          and {x['seed']+'_B'for x in tasks}==set(r),'different 576 cohort')
    return dict(binding=buildid(),group=g,reference=uid,ramp=prior,clock=48,entry=12,module='clock39',
                tasks=tasks,programs={x['seed']:list(ARMS)for x in tasks},
                aux=old['aux'],files=ev.codebook(SOURCES))

@lru_cache(3)
def bound(g,uid):
    plan=read(D/'runs'/('clock_'+g)/'plan.json')
    check(digest(plan)==uid and plan['group']==g and plan['entry']==12 and
          plan['files']==ev.codebook(SOURCES) and plan['binding']==buildid(),'dispatch drift')
    return plan
def sub(uid,g,x):
    p=bound(g,uid);src=branch34.fetch_student(g,x);aux=p['aux']
    check(x in p['tasks'] and p['programs'][x['seed']]==list(ARMS),'different task')
    def generate():
        cp={576:None}
        orig=student34.fly(x,capture=cp)
        student34.identical(src,orig)
        check(cp[576] is not None and improve37.eligible(at(orig['decisions'][12])),'coverage')
        t={}
        for k in ARMS:
            check_space()
            v=student34.fly(x,program(k,aux),resume=cp[576])
            student34.first_change(orig,v)
            t[k]=v
        orig['trials']=t
        return orig
    key=x['seed']+'_B'
    q=record(uid,key,x,'paired_branches',generate,lambda z:None,extra=dict(module='clock39',programs=list(ARMS)))
    u=unpack(uid,key,q['sha'])
    student34.identical(src,u)
    check(set(u['trials'])==set(ARMS),'incomplete panel')
    meta={}
    for k in ARMS:
        z=u['trials'][k]
        student34.validate(x,program(k,aux),z)
        check(z['restart_s']==576 and u['decisions'][12]['state_sha256']==z['decisions'][12]['state_sha256'],'checkpoint')
        e=student34.first_change(u,z)
        check(e['plan_s'] is None or e['plan_s']>=48*clock(k),'before clock')
        meta[k]=dict(status='MEASURED' if e['adv'] is not None else 'UNCHANGED',**row(z),**e)
    return dict(**q,trials=meta)

def effect(pairs,a,b):
    # positive means b improved on a.
    q=[(r[a],r[b])for r in pairs];wins=[r for r in pairs if r[b]['hit']>r[a]['hit']]
    losses=[r for r in pairs if r[b]['hit']<r[a]['hit']]
    out=dict(A=a,B=b,n=len(q),A_hits=sum(z['hit']for z,w in q),B_hits=sum(w['hit']for z,w in q),
        gains=len(wins),losses=len(losses),
        gained_T_only=sum(x['pair']=='01'for x in wins),gained_both_missed=sum(x['pair']=='00'for x in wins),
        gained_short=sum(x['cause']=='short'for x in wins),lost_I=sum(x['I']['hit']for x in losses),
        dG=float(np.mean([w['G']-z['G'] for z,w in q])))
    check(out['B_hits']-out['A_hits']==out['gains']-out['losses'],'pair identity')
    return out

def compare(g):
    groups={k:verified(k+'_'+g,True) for k in ('early','ramp','clock')}
    allcases=compare34.sample(g,raw=False)
    cases={x['seed']:x for x in allcases}
    meta=read(D/'runs'/('clock_'+g)/'plan.json')
    check(meta==design(g),'inputs')
    cross=[];margins=[]
    for x in meta['tasks']:
        s=x['seed'];q=cases[s];key=s+'_B'
        for k in groups:
            if key not in groups[k][1]:check(k=='early','missing fixed exposure');continue
            r=groups[k][1][key]
            check(all(r[t]==q['I'][t] for t in ('hit','G','time','d','v','violation')),'anchor mismatch')
            q.update(r['trials'])
        full=all(k in q and q[k]['status']in ('UNCHANGED','MEASURED')for k in ('light','catch','light_now','catch_later'))
        margins.append(dict(seed=s,tile=x['tile'],common=int(full)))
        if full:cross.append(q)
    out=D/'reports'/('clock_'+g)
    table(out/'coverage.csv',margins)
    if not cross:raise ValueError('no complete timing cross')
    comps=[effect(cross,a,b) for a,b in [
        ('catch_later','catch'),('light','light_now'),('light_now','catch'),('light','catch_later'),
        ('I','light_now'),('I','catch_later'),('I','catch'),('I','light')]]
    table(out/'factorial.csv',comps)
    save(out/'sources.json',dict(inputs={k:v[0]for k,v in groups.items()},n=len(margins),common=len(cross),
        note='training only. Effects restricted to the intersection, with eligibility at 576 s for new options.'))
    for c in comps:print(*(c[k]for k in ('A','B','n','A_hits','B_hits','gains','losses','gained_short')))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('group',choices=population.LEARN)
    cli.add_argument('--report',action='store_true')
    a=cli.parse_args();g=a.group
    if not a.report:
        p=design(g);tag='clock_'+g
        pool_run(tag,p,sub,[(g,x)for x in p['tasks']])
        branch34.report(tag)
        arms39.report(g,'clock')
    compare(g)
