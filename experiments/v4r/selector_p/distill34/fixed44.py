"""Export an unchanged constant program with both panel and parent manifests.

The reference selector is the existing value35.actor constant path. A complete
binding also includes each paired I/T cohort for identical in-sample replays.
"""
from bench import *
import argparse,population,select35,value35,evaluate34,energy35

def freeze(name,arm):
    check(name.isidentifier() and name!='confirm' and arm in energy35.DEFAULT,'control')
    check(not (D/'freeze'/(name+'.json')).exists(),'already frozen')
    check(not any((D/'runs'/g).exists()for g in population.TEST),'confirmation already opened')
    runs=['energy_'+g for g in population.LEARN]
    spec,rows=select35.inputs(runs)
    model,_=select35.model(spec,rows,'constant_'+arm)
    start=value35.choice_clock(spec)[arm]
    check(arm==model['constant'] and 'heads'not in model and start==energy35.clock(arm),'actor')
    ids={}
    for g,k in zip(population.LEARN,runs):
        uid,_=verified(g,True);ids[g]=uid
        p=read(D/'runs'/k/'plan.json')
        check(p['reference']==uid and p['tasks']==population.cases(g) and p['group']==g,'source')
        ids[k]=verified(k,True)[0]
    for k in spec['aux']['forecast']['sources']:ids[k]=verified(k,True)[0]
    check(len(rows)==868 and len({x['seed']for x in rows})==868,'denominator')
    b=evaluate34.freeze(name,model,'value35',value35.SOURCES,ids,
          dict(method='constant_'+arm,first=start*48,n=len(rows),entry=sha(Path(__file__).read_bytes()),
               reward_selector=False,scope='fixed trigger, feedback inside the program'))
    print(name,b['policy_sha'],b['description'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('arm',choices=energy35.DEFAULT)
    a=p.parse_args();freeze(a.name,a.arm)
