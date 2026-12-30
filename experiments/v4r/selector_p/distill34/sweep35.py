"""Cohort-bound extension for controlled action coverage and matched program exploration."""
from bench import *
from student34 import fly,validate,identical,first_change
from branch34 import report,fetch_student
import population, importlib

@lru_cache(4)
def library(name):
    check(name in ('probe35','energy35','improve36','improve37','improve38'),'unknown intervention family')
    m=importlib.import_module(name)
    check(Path(m.__file__).resolve()==D/(name+'.py'),'program source')
    return m

@lru_cache(3)
def spec(name,uid):
    p=read(D/'runs'/name/'plan.json')
    check(digest(p)==uid and p['files']==signature(p['module']),'plan binding')
    return p
def signature(name):
    m=library(name)
    return {k:sha((D/(k+'.py')).read_bytes())for k in sorted(set(m.SOURCES)|
           {'sweep35','branch34','student34','population',name})}

def group(uid,name,x):
    p=spec(name,uid)
    group_name=p['group']
    opts=library(p['module'])
    programs=p['programs'][x['seed']]
    times={k:opts.clock(k)for k in programs}
    check(all(0<i<25 for i in times.values()),'non-opening start required')
    src=fetch_student(group_name,x)
    def generate():
        cp={i*48:None for i in times.values()}
        orig=fly(x,capture=cp)
        identical(src,orig)
        trials={}
        for k,i in times.items():
            check_space()
            if cp[i*48] is None:
                check(len(orig['decisions'])<=i,'missing exposed state')
                trials[k]=None
                continue
            z=fly(x,opts.program(k,p['aux']),resume=cp[i*48])
            first_change(orig,z)
            trials[k]=z
        orig['trials']=trials
        return orig
    def review(u):
        identical(src,u)
        check(set(u['trials'])==set(times),'missing branch')
        out={}
        for k,i in times.items():
            z=u['trials'][k]
            if z is None:
                check(len(u['decisions'])<=i,'incorrect unobserved state')
                out[k]=dict(status='NOT_REACHED',adv=None)
                continue
            validate(x,opts.program(k,p['aux']),z)
            check(z['restart_s']==48*i and u['decisions'][i]['state_sha256']==z['decisions'][i]['state_sha256'],'state changed before branch')
            effects=first_change(u,z)
            check(effects['plan_s'] is None or effects['plan_s']>=48*i,'too early')
            out[k]=dict(status='MEASURED' if effects['adv'] is not None else 'UNCHANGED',**row(z),**effects)
        return out
    h=x['seed']+'_B'
    q=record(uid,h,x,'paired_branches',generate,lambda u:None,extra=dict(programs=programs,module=p['module']))
    return dict(**q,trials=review(unpack(uid,h,q['sha'])))

def run(name,source,rows,module,programs,aux=None,n=5):
    check(source in population.LEARN,'source')
    uid,rs=verified(source,True)
    tasks=population.cases(source)
    check(len(set(r['seed']for r in rows))==len(rows)>0 and all(x in tasks for x in rows),'bad training pool')
    check(set(programs)=={x['seed']for x in rows},'programs')
    check(all(len(a)==len(set(a))>0 for a in programs.values()),'duplicate arm')
    check(read(D/'runs'/source/'plan.json')['binding']==buildid(),'baseline identity')
    p=dict(mode='offline training actions only',binding=buildid(),module=module,files=signature(module),
           group=source,tasks=rows,clock=48,programs=programs,aux=aux,reference=uid)
    pool_run(name,p,group,[(name,x) for x in rows],n)
    report(name)
