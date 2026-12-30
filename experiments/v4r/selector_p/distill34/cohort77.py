"""Independent sampling before any new train/dev/confirmation labels are generated.
The old outcomes suggest which hypotheses to test only. No row from those panels enters a fit.
"""
from design76 import *

BASES={'learn':(764770000,6),'dev':(764780000,4),'check':(764790000,12)}
LEARN=['J','p2_ease','p3_ease','p5_ease','p7_ease','p3_up','p3_down']
def subjects():
    pools={key:fresh(*item)for key,item in BASES.items()}
    prior=population_check()
    allcases=[x for v in pools.values()for x in v]
    panel54.independent(allcases,prior)
    check(len(allcases)==136*sum(t for _,t in BASES.values()),'size')
    for key,xs in pools.items():
        check(len({t['seed']for t in xs})==len(xs) and len({t['tile']for t in xs})==136 and
             set(Counter(t['tile']for t in xs).values())=={BASES[key][1]},'not balanced')
    return pools

def lock_split():
    pools=subjects()
    info={name:dict(start=start,reps=r,n=len(pools[name]),sha=digest(pools[name])) for name,(start,r) in BASES.items()}
    save(ROOT/'splits77.json',dict(design=info,cohort=sha(Path(__file__).read_bytes()),
         parent=pulse76.FROZEN,prior=digest(sorted(set(str(t['seed'])for t in population_check()))),
         note='No previous dataset used for fitting. Masks are fixed by split. No reuse of check for selection.'))
    register(plan('learn',pools['learn'],LEARN,
             'Training and within-fit tile holdout only. All seven arms on all tasks.',
             trace=['J']))
    print([(name,x['n']) for name,x in info.items()])

def split(key):
    lock=read(ROOT/'splits77.json')
    check(lock['cohort']==sha(Path(__file__).read_bytes()) and lock['parent']==pulse76.FROZEN,'registry drift')
    x=subjects()[key];check(lock['design'][key]['sha']==digest(x),'identity')
    return x

if __name__=='__main__':lock_split()
