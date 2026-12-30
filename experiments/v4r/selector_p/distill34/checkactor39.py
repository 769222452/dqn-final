"""Check the actually serialized actor on the exact measured training histories.

No model is fitted and no new simulation is counted by this command. In a
separate job the developer and holdout flights always start at time zero.
"""
from bench import *
import argparse, student34, replay35, population, reflight39 as refly, compare34, evaluate34 as ev

def source_data(g,models):
    check(g in population.LEARN,'training only')
    u=compare34.source(g)
    data={g:u}
    for body in models.values():
        check(body['training'].get(g)==u[0],'not trained on group')
        for prefix in ('energy','ramp','early','memory','advance','clock'):
            part=prefix+'_'+g
            if part not in body['training']:continue
            if part not in data:data[part]=verified(part,True)
            check(body['training'][part]==data[part][0],'stale training panel')
            source=read(D/'runs'/part/'plan.json')
            check(source['group']==g and source['reference']==u[0],'wrong parent')
    return data

def deploy(models):
    # Each closure is initialized once with its frozen, content-checked file.
    return {k:ev.deployed(k,digest(b)) for k,b in models.items()}

def task(x,group,data,models,actors):
    s=x['seed'];key=s+'_I'
    h,base=data[group]
    b=base[key];u=unpack(h,key,b['sha'])
    check(all(b[q]==value for q,value in row(u).items()),'student receipt')
    cache={};events={}
    for name,act in actors.items():
        a,t=replay35.rollout_key(act,u)
        source=refly.source_for(a,group)
        check(source in models[name]['training'],'untrained action')
        if a:
            if source not in cache:
                index,panel=data[source];id2=s+'_B'
                rec=panel[id2];v=unpack(index,id2,rec['sha'])
                student34.identical(u,v)
                cache[source]=rec,v
            rec,v=cache[source]
            z=v['trials'][a];r=rec['trials'][a]
            check(z and r['status'] in ('MEASURED','UNCHANGED') and z['events34'][0]['i']==t,'clock/data')
            check(all(r[q]==value for q,value in row(z).items()),'counterfactual receipt')
        else:
            # The original anchor was generated without a dispatch logger.
            # Use its fully logged, identically re-flown parent instead.
            src='energy_'+group
            check(src in models[name]['training'],'missing complete parent')
            if src not in cache:
                index,panel=data[src];id2=s+'_B'
                rec=panel[id2];parent=unpack(index,id2,rec['sha'])
                student34.identical(u,parent)
                cache[src]=rec,parent
            z=cache[src][1]
            check(z['events34']==[],'intervened anchor')
        student34.validate(x,act,z)
        check(all(e['method']==a for e in z['events34']),'multiple choices')
        delta=student34.first_change(u,z)
        if a:check(all(delta[q]==r[q] for q in delta),'changed return on the branch')
        events[name]=dict(seed=s,tile=x['tile'],arm=a or 'I',time=None if t is None else int(48*t),
                 I=b['hit'],T=base[s+'_T']['hit'],J=row(z)['hit'],**delta)
    return events

def run(names,g):
    bodies={n:ev.artifact(n) for n in names}
    check(names and len(bodies)==len(names),'distinct models')
    data=source_data(g,bodies);actors=deploy(bodies)
    records=[task(x,g,data,bodies,actors)for x in population.cases(g)]
    for name,b in bodies.items():
        rows=[x[name]for x in records]
        check(len(rows)==len({x['seed']for x in rows}),'duplicate task')
        out=D/'reports'/('check_'+name)
        table(out/(g+'.csv'),rows)
        src={k:v[0]for k,v in data.items()if k in b['training']}
        summary={key:sum(x[key] for x in rows)for key in ('I','T','J','recovered','lost','new_violation')}
        save(out/(g+'.json'),dict(panels=src,model=b['policy_sha'],file=digest(b),n=len(rows),counts=summary,
            chosen=dict(Counter(r['arm']for r in rows)),entry=sha(Path(__file__).read_bytes()),
            scope='in-sample check on existing physical trajectories. No new evaluations.'))
        print(name,g,len(rows),summary)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('models',nargs='+')
    q.add_argument('--groups',choices=population.LEARN,nargs='+',default=list(population.LEARN))
    a=q.parse_args()
    for g in a.groups:run(a.models,g)
