"""Exploratory first-segment corrections on already observed student inputs.

The distilled opening and the first three decisions are untouched. Every
training subject passing the predeclared state filter gets the same menu,
including prior successes. No teacher request is used by any program.
"""
from bench import *
import argparse, population, branch34, arms39, student34, improve37, evaluate34, compare34
from learn34 import at
from response34 import variables
SOURCES=('phase39','student34','branch34','population','arms39','learn34',
         'improve37','improve36','coast37','response34','energy35','response35','options34')
START=3
ARMS=tuple(a+h for a in ('pressure','reduce','combined')for h in ('_alone','_tail'))
def eligible(p):
    check(p.tick==START,'first segment time')
    k,a,t=variables(p.obs)
    return bool(k<=60. and a<=.70)

def program(a,aux):
    check(a in ARMS,'unknown first segment')
    rule,tail=a.split('_')
    co=np.asarray(aux['coast']['coef']);beta=np.asarray(aux['one']['beta'])
    def apply(hist,p):
        if p.tick<START:return p.student,None
        if p.tick==START:check(eligible(p),'first segment coverage')
        y=list(p.student)
        if p.tick<=8:
            if rule in ('pressure','combined'):y[0]=improve37.band(p,0,.90)
            if rule in ('reduce','combined')and p.tick>=6:y[3]=improve37.band(p,3,0.)
        if p.tick>=12 and tail=='tail':
            r,w=improve37.first_moment(p,co,beta,'catch')
            j=1 if p.tick<=16 else 2
            y[j]=improve37.band(p,j,r);y[j+3]=improve37.band(p,j+3,w)
            if p.tick==16:
                y[2]=improve37.band(p,2,.95);y[5]=improve37.band(p,5,0.)
        return y,a
    return apply

def design(group,log=False):
    check(group in population.LEARN,'training only')
    uid,items=compare34.source(group,True)
    tasks=[];coverage=[]
    for x in population.cases(group):
        s=x['seed'];key=s+'_I'
        u=unpack(uid,key,items[key]['sha']);q=u['decisions']
        status='NOT_REACHED';k0=None;a=None
        if len(q)>START:
            p=at(q[START]);k0,a,t=variables(p.obs)
            status='ELIGIBLE' if eligible(p) else 'OUTSIDE'
            if status=='ELIGIBLE':tasks.append(x)
        coverage.append(dict(seed=s,tile=x['tile'],status=status,surplus=k0,required=a))
    if log:table(D/'reports'/('phase_'+group)/'coverage.csv',coverage)
    check(tasks,'empty cohort')
    return dict(binding=buildid(),group=group,reference=uid,entry=START,clock=48,
        module='phase39',programs={x['seed']:list(ARMS)for x in tasks},tasks=tasks,
        files=evaluate34.codebook(SOURCES),aux=improve37.material())

@lru_cache(4)
def inputs(g,uid):
    p=read(D/'runs'/('phase_'+g)/'plan.json')
    check(digest(p)==uid and p['binding']==buildid()and p['group']==g and
          p['files']==evaluate34.codebook(SOURCES),'version')
    return p

def job(uid,g,x):
    p=inputs(g,uid);aux=p['aux']
    s=x['seed'];key=s+'_B';b=branch34.fetch_student(g,x)
    check(x in p['tasks'] and p['programs'][s]==list(ARMS),'group')
    def make():
        t=START*48
        cp={t:None}
        orig=student34.fly(x,capture=cp)
        student34.identical(b,orig)
        check(cp[t] is not None and eligible(at(orig['decisions'][START])),'missing state')
        trials={}
        for a in ARMS:
            check_space()
            v=student34.fly(x,program(a,aux),resume=cp[t])
            student34.first_change(orig,v)
            trials[a]=v
        orig['trials']=trials
        return orig
    z=record(uid,key,x,'paired_branches',make,lambda x:None,extra=dict(module='phase39',arms=list(ARMS)))
    u=unpack(uid,key,z['sha'])
    student34.identical(b,u)
    check(set(u['trials'])==set(ARMS),'truncated')
    output={}
    for a in ARMS:
        v=u['trials'][a]
        student34.validate(x,program(a,aux),v)
        check(v['restart_s']==144 and u['decisions'][START]['state_sha256']==v['decisions'][START]['state_sha256'],'state')
        diff=student34.first_change(u,v)
        check(diff['plan_s'] is None or diff['plan_s']>=(288 if a.startswith('reduce')else 144),'clock')
        output[a]=dict(status='MEASURED'if diff['adv']is not None else 'UNCHANGED',**row(v),**diff)
    return dict(**z,trials=output)

def report(g):
    tag='phase_'+g
    uid,z=verified(tag,True)
    check(read(D/'runs'/tag/'plan.json')==design(g),'source')
    panels={};ids={tag:uid}
    for side in ('energy','ramp','early','memory'):
        k=side+'_'+g
        ids[k],panels[side]=verified(k,True)
    paired={r['seed']:r for r in compare34.sample(g,raw=False)}
    records=[]
    for k,r in sorted(z.items()):
        x=paired[r['seed']]
        outcomes=[v for db in panels.values()if k in db for v in db[k]['trials'].values()]
        prior=bool(r['hit']or any(v.get('hit')for v in outcomes))
        choices=[a for a,v in r['trials'].items()if v['hit']]
        records.append(dict(seed=r['seed'],tile=r['tile'],pair=x['pair'],cause=x['cause'],
            I=r['hit'],T=x['T']['hit'],previous_any=int(prior),added=int(not prior and bool(choices)),
            successful_options=' '.join(sorted(choices))))
    out=D/'reports'/tag
    table(out/'scope.csv',records)
    save(out/'source.json',dict(inputs=ids,source=sha(Path(__file__).read_bytes()),n=len(records),
        baseline='original, early, ramp, energy and memory option bank only',added=sum(r['added'] for r in records)))
    print('formerly outside the initial bank',sum(1-r['previous_any']for r in records),
          'new observed recovery possibilities',sum(r['added']for r in records))

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('group',choices=population.LEARN)
    cli.add_argument('--report',action='store_true')
    a=cli.parse_args();g=a.group
    if not a.report:
        name='phase_'+g;p=design(g,True)
        pool_run(name,p,job,[(g,x)for x in p['tasks']])
        branch34.report(name);arms39.report(g,'phase')
    report(g)
