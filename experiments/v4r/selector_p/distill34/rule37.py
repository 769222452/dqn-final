"""Predeclared observable control, sharing the response estimates but no learned return gate.

Selection variables use the same measurement availability as the learned options.
This is a development comparator. The teacher is never called.
"""
from bench import *
from response34 import variables
import energy35, improve36, improve37, bank37, coast37
from learn34 import at
import evaluate34, select35, population
import argparse

SOURCES=bank37.SOURCES+('rule37',)
def select(p,last,coef,early):
    i=p.tick
    if i<12:return None
    k,a,t=variables(p.obs)
    if early and i==12 and improve37.eligible(p):
        d,v,_,_=coast37.demands(p.obs,coef)
        # Compare the estimated no-brake boundary with the requested terminal speed.
        if a<.485 and v< -16. and d<5.:return 'catch'
    if i==16 and a>.90:
        measured=(last.obs[1]-p.obs[1])*800./48.
        next_k=k+.5*(a-measured)*t*48./1000.
        if next_k< -2.:return 'pace'
    if i==17 and a>.90 and (abs(k)>1.5 or a>1.20):return 'trim'
    return None

def actor(model):
    spec=model['spec']
    options=bank37.program_table(spec)
    co=np.asarray(spec['coast']['coef'])
    def apply(history,p):
        arm=next((name for old,z,name in history if name),None)
        if arm is None:
            if p.tick not in (12,16,17):return p.student,None
            arm=select(p,history[-1][0],co,model['early'])
            if not arm:return p.student,None
            check(bank37.enabled(arm,p) and p.tick==bank37.clock(spec)[arm],'bad eligibility')
        return options[arm](history,p)
    return apply

def fixed(group,rows,spec,early):
    uid,db=verified(group,True)
    preds=[]
    coef=np.asarray(spec['coast']['coef'])
    for r in rows:
        if r['group']!='energy_'+group:continue
        key=r['seed']+'_I'
        seq=unpack(uid,key,db[key]['sha'])['decisions']
        arm=None
        for i in (12,16,17):
            if i>=len(seq):break
            arm=select(at(seq[i]),at(seq[i-1]),coef,early)
            if arm:
                check(arm in r['menu'][i],'no actual comparison')
                break
        preds.append(select35.score(r,'simple_early' if early else 'simple_late',arm,'fixed'))
    return preds

def run(name,groups,ramp=False,freeze=False):
    spec,rows,sources=bank37.build(groups,ramp)
    z=[p for g in groups for p in fixed(g,rows,spec,ramp)]
    out=D/'reports'/name
    stats=select35.summarize(z)
    table(out/'pairs.csv',z);table(out/'scores.csv',stats)
    print(stats)
    save(out/'identity.json',dict(early=ramp,binding=evaluate34.codebook(SOURCES),sources=sources))
    if freeze:
        check(name!='confirm','not the confirmation gate')
        p=evaluate34.freeze(name,dict(spec=spec,early=ramp),'rule37',SOURCES,sources,
            dict(n=len(rows),method='observable threshold, no terminal-return regression'))
        print(p['policy_sha'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('groups',nargs='+',choices=population.LEARN)
    p.add_argument('--early',action='store_true')
    p.add_argument('--freeze',action='store_true')
    o=p.parse_args()
    run(o.name,o.groups,o.early,o.freeze)
