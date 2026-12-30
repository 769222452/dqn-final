"""End-to-end, teacher-free candidate evaluation. The tested program gets no reference trajectory."""
from bench import *
import population
import student34
import compare34
import importlib
import argparse

def codebook(modules):
    check(modules and all(isinstance(x,str) and x.isidentifier() and x.endswith(('34','35','36','37','38','39')) or x=='population' for x in modules),'program modules')
    return {x:sha((D/(x+'.py')).read_bytes())for x in sorted(set(modules)|{'student34','evaluate34','compare34','population'})}

def freeze(name,policy,entry,modules,training,extra=None):
    check(name.isidentifier() and entry in modules,'model id')
    for k in training:
        check(k not in population.TEST,'no audit training')
        uid,_=verified(k)
        check(uid==training[k],'training identity')
        plan=read(D/'runs'/k/'plan.json')
        check(plan.get('group',k) in population.LEARN,'learning on development or audit data')
    body=dict(name=name,entry=entry,policy_sha=digest(policy),policy=policy,
              modules=codebook(modules),training=training,description=extra,
              binding=buildid(),cohorts=sha((population.BASE/'index.json').read_bytes()),
              protocol=sha((D/'protocol.md').read_bytes()))
    save(D/'freeze'/(name+'.json'),body)
    return body

def artifact(name):
    body=read(D/'freeze'/(name+'.json'))
    check(body['name']==name and body['policy_sha']==digest(body['policy'])and
          body['binding']==buildid() and body['modules']==codebook(body['modules']) and body['entry']in body['modules']and
          body['protocol']==sha((D/'protocol.md').read_bytes())and
          body['cohorts']==sha((population.BASE/'index.json').read_bytes()),'policy mismatch')
    return body

@lru_cache(2)
def deployed(name,expected):
    b=artifact(name)
    check(digest(b)==expected,'model drift')
    module=importlib.import_module(b['entry'])
    check(Path(module.__file__).resolve()==D/(b['entry']+'.py'),'wrong package')
    return module.actor(b['policy'])

def simulate(uid,x,name,expected):
    policy=deployed(name,expected)
    def make():
        u=student34.fly(x,policy)
        u['frozen_id']=expected
        return u
    def review(u):
        check(u['frozen_id']==expected and u['restart_s']==0,'must be a fresh complete rollout')
        student34.validate(x,policy,u)
    return record(uid,x['seed']+'_J',x,'J',make,review,extra=expected)

def eval_name(name,k):
    check(k in population.DEVELOP+population.TEST+population.LEARN,'group')
    if k in population.TEST:check(name=='confirm','candidate must be frozen before audit')
    return 'eval_'+name+'_'+k

def run(name,k,workers=5):
    key=eval_name(name,k)
    b=artifact(name)
    reference,_=compare34.source(k,True)
    tasks=population.cases(k)
    expected=digest(b)
    plan=dict(frozen_id=expected,policy_sha=b['policy_sha'],basis=reference,tasks=tasks,role='J',cohort=k,
              frozen_model=name,description='autonomous complete simulation, no checkpoint, no teacher')
    jobs=[(x,name,expected)for x in tasks]
    pool_run(key,plan,simulate,jobs,workers)
    return report(name,k)

def report(name,k):
    key=eval_name(name,k)
    b=artifact(name)
    idx,rr=verified(key,True)
    base,rs=compare34.source(k,True)
    plan=read(D/'runs'/key/'plan.json')
    check(plan['frozen_id']==digest(b) and plan['policy_sha']==b['policy_sha'] and
          plan['basis']==base and plan['tasks']==population.cases(k) and plan['cohort']==k,'report identity')
    check(set(rr)=={x['seed']+'_J'for x in plan['tasks']},'incomplete candidate data')
    out=D/'reports'/key
    alt={};trace=[]
    for x in plan['tasks']:
        s=x['seed']
        old=rs[s+'_I'];new=rr[s+'_J']
        u=unpack(base,old['key'],old['sha'])
        v=unpack(idx,new['key'],new['sha'])
        check(v['frozen_id']==digest(b) and v['restart_s']==0 and not v['labels'],'candidate provenance')
        check(all(new[j]==val for j,val in row(v).items()) and new['method']=='J','inconsistent candidate receipt')
        t=rs[s+'_T'];teacher=unpack(base,t['key'],t['sha'])
        check(teacher['data']['labels'][0][0]==u['decisions'][0]['obs']==v['decisions'][0]['obs'],'initial observations')
        diff=student34.first_change(u,v)
        alt[s]=new
        z=dict(seed=s,tile=x['tile'],choice=v['events34'][0]['method'] if v['events34'] else 'I',
               decisions=len(v['decisions']),count=sum(e['changed'] for e in v['events34']),
               extra_s=v['actor_extra_s'],**diff)
        for tag,trajectory in (('I',u),('T',teacher),('J',v)):
            r=trajectory['data']['row']
            z[tag+'_wall']=r['wall_s']
            z[tag+'_high']=r['controller']['optimization_wall_s' if tag=='T' else 'inference_wall_s']
        trace.append(z)
    pairs=compare34.sample(k,alt,raw=False)
    table(out/'trace.csv',trace)
    a=compare34.summarize(out,pairs,boot=k in ('confirm','focus_confirm'))
    print(key,a['stats'],a['comparisons'])
    return a

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('cohort')
    parser.add_argument('--report',action='store_true')
    parser.add_argument('--workers',type=int,default=5)
    p=parser.parse_args()
    if p.report:report(p.name,p.cohort)
    else:run(p.name,p.cohort,p.workers)
