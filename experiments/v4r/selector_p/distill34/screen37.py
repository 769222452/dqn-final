"""Whole-tile cross-fitting of real continuation returns. No development case is read."""
from bench import *
import argparse
import bank37 as bank, return37 as r, value35, select35, evaluate34, population

def assess(spec,rows,variants):
    x=[]
    for fold,tr,te in value35.folds(rows):
        heads,_=r.fit(tr,spec,variants,export=True)
        check(not {q['tile'] for q in tr}&{q['tile'] for q in te},'outer tile leakage')
        for k,setting in variants.items():
            model=dict(heads=r.as_arrays(heads[k]),setting=setting)
            for q in te:
                a=r.first(model,q)
                x.append(select35.score(q,k,a,fold))
    return x

def ceiling(rows,spec):
    z=[]
    for q in rows:
        b=q['base'];t=q['teacher'];s=q['seed']
        opts=[a for acts in q['menu'].values() for a in acts]
        wins=[a for a in opts if q['trials'][a]['hit']]
        harms=[a for a in opts if not q['trials'][a]['hit'] and b['hit']]
        z.append(dict(seed=s,tile=q['tile'],group=q['group'],I=b['hit'],T=t['hit'],
                d=b['d'],v=b['v'],included=len(opts),possible=int(bool(wins or b['hit'])),
                rescuable=int(not b['hit'] and bool(wins)),risk=int(bool(harms)),
                helpful=' '.join(wins) if not b['hit'] else '',harmful=' '.join(harms)))
    return z

def cv(name,groups,ramp,memory=False):
    spec,rows,ids=bank.build(groups,ramp,memory)
    settings=r.settings()
    out=D/'reports'/name
    best=ceiling(rows,spec)
    table(out/'coverage.csv',bank.summary(rows))
    table(out/'measured_options.csv',best)
    x=assess(spec,rows,settings)
    # Single-program comparisons retain the base student whenever that program
    # has not been defined for the current state. No imagined arm gets a reward.
    for a,j in bank.clock(spec).items():
        for q in rows:
            key=a if a in q['menu'].get(j,()) else None
            x.append(select35.score(q,'constant_'+a,key,'fixed'))
    table(out/'crossfit.csv',x)
    allstats=select35.summarize(x)
    table(out/'scores.csv',allstats)
    for group in groups:
        table(out/(group+'.csv'),select35.summarize([q for q in x if q['run']=='energy_'+group]))
    save(out/'selection.json',dict(groups=groups,ramp=ramp,ids=ids,spec=spec,settings=settings,
        source=evaluate34.codebook(r.SOURCES+('screen37',)),purpose='cross-fitted choices, not deployment or confirmatory evidence'))
    print('number of potential hits in measured programs incl. I, not a policy:',sum(q['possible'] for q in best))
    print('policy I T J gains losses T-gains both-miss gains S-only losses shortfall gains unsafe early')
    for q in allstats:
        print(*(q[k]for k in ('method','I','T','J','gain','loss','Tgain','both_miss_gain','lostS','short_gain','unsafe','early')))

def freeze(name,groups,ramp,key,memory=False):
    check(name!='confirm','one-shot confirmation separately')
    spec,rows,ids=bank.build(groups,ramp,memory)
    s=r.settings()[key]
    log=[]
    heads,later=r.fit(rows,spec,{key:s},record=log,export=True)
    table(D/'freeze'/(name+'_wait.csv'),log)
    p=dict(spec=spec,setting=s,heads=r.encode_heads(heads[key]))
    b=evaluate34.freeze(name,p,'return37',r.SOURCES,ids,
       dict(method=key,groups=groups,ramp=ramp,memory=memory,n=len(rows),screen=sha(Path(__file__).read_bytes())))
    print('frozen research candidate',name,b['policy_sha'])

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('name')
    arg.add_argument('groups',nargs='+',choices=population.LEARN)
    arg.add_argument('--no-ramp',action='store_true')
    arg.add_argument('--memory',action='store_true')
    arg.add_argument('--freeze',choices=tuple(r.settings()))
    a=arg.parse_args()
    if a.freeze:freeze(a.name,a.groups,not a.no_ramp,a.freeze,a.memory)
    else:cv(a.name,a.groups,not a.no_ramp,a.memory)
