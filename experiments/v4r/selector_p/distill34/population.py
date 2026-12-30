"""Pre-outcome registration of old diagnostics, learning and new paired cohorts."""
from bench import *
import anchor, re, argparse

BASE=D/'cohorts'
SOURCE='282479426ace30845b66754eb05f0fe6599ab2e38f2faf6f5419dea41cdb505a'
NEW={'fresh_fit':(764340000,3),'development':(764360000,2),'focus_dev':(764370000,8),
     'confirm':(764380000,8),'focus_confirm':(764390000,24)}
LEARN=('historical','rescue_fit','fresh_fit')
DEVELOP=('development','focus_dev')
TEST=('archive','confirm','focus_confirm')
def old():
    f=ARCH/'teacher_comparison/R03_vs_teacher.csv'
    check(sha(f.read_bytes())==SOURCE,'unrecognized reference')
    rows=[x for x in readt(f) if x['split']=='fit']
    check(len(rows)==len(set(r['seed'] for r in rows))==11840,'wrong historical cohort')
    check(Counter(r['S_hit']+r['T_hit'] for r in rows)=={'10':463,'01':530,'00':2713,'11':8134},'counts')
    return rows

def register():
    rows=old()
    grid={}
    for r in rows:
        normalized(r)
        check(grid.setdefault(r['tile'],r['direction'])==r['direction'],'grid consistency')
    check(len(grid)==136,'grid drift')
    used={r['seed']:r for r in anchor.tasks()}
    for r in rows:
        if r['seed'] in used:
            check(normalized(r)==normalized(used[r['seed']]),'mismatched seed')
    buckets={'historical':list(used.values()),'rescue_fit':[],'archive':[]}
    def add(k,r):
        z=normalized(r)
        check(z['seed'] not in used,'duplicate')
        used[z['seed']]=z
        buckets[k].append(dict(**z,source='old_'+r['S_hit']+r['T_hit'],direction=r['direction']))
    rand=np.random.default_rng(2026122901)
    def choose(s,cond,n,k):
        a=[r for r in rows if r['S_hit']+r['T_hit']==s and r['seed'] not in used and cond(r)]
        rand.shuffle(a)
        check(len(a)>=n,'not enough in stratum')
        for x in a[:n]:add(k,x)
    choose('01',lambda r:float(r['S_D'])< -5,80,'rescue_fit')
    choose('01',lambda r:float(r['S_D'])>5,28,'rescue_fit')
    choose('01',lambda r:abs(float(r['S_D']))<=5,48,'rescue_fit')
    choose('11',lambda r:abs(float(r['S_D']))>=3.5 or abs(float(r['S_V']))>=17,60,'rescue_fit')
    choose('11',lambda r:True,48,'rescue_fit')
    choose('00',lambda r:abs(float(r['S_D']))<=25 and abs(float(r['S_V']))<=75,48,'rescue_fit')
    choose('10',lambda r:True,463,'archive')
    choose('01',lambda r:True,364,'archive')
    choose('11',lambda r:True,136,'archive')
    for k in ('rescue_fit','archive'):
        rand.shuffle(buckets[k])
    for k,(start,n) in NEW.items():
        rng=np.random.default_rng([2026122902,start])
        group=[t for t in sorted(grid) if not k.startswith('focus') or grid[t]=='long_slow']
        check(len(group)==(14 if k.startswith('focus') else 136),'population')
        buckets[k]=[]
        for rep in range(n):
            for tile in rng.permutation(group):
                i,j=map(int,re.fullmatch('x(-?\d+)y(-?\d+)',tile).groups())
                a,b=rng.uniform(size=2)
                s=str(start+len(buckets[k]))
                x=normalized(dict(seed=s,split='fit',task='cv17_fit_'+s+'_0',tile=str(tile),
                       target_range_km=round(2187.5+12.5*(i+a),8),target_speed_mps=round(1325+25*(j+b),8)))
                check(s not in used and s not in {r['seed'] for r in rows},'overlap')
                used[s]=x
                buckets[k].append(dict(**x,source=k,direction=grid[tile],rep=rep))
    check(len(used)==len({(x['target_range_km'],x['target_speed_mps']) for x in used.values()}),'target overlap')
    manifest={}
    for k,w in buckets.items():
        save(BASE/(k+'.json'),w)
        manifest[k]=dict(n=len(w),sha=digest(w),role='fit' if k in LEARN else ('dev' if k in DEVELOP else 'audit'))
    save(BASE/'index.json',dict(files=manifest,source=SOURCE,grid=grid,entry=sha(Path(__file__).read_bytes())))
    print({k:len(w) for k,w in buckets.items()})

def cases(k):
    index=read(BASE/'index.json')
    check(index['entry']==sha(Path(__file__).read_bytes()) and index['source']==SOURCE,'population version')
    a=read(BASE/(k+'.json'))
    check(digest(a)==index['files'][k]['sha'] and len(a)==index['files'][k]['n'],'population integrity')
    return a

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('operation',choices=('register',)+LEARN+DEVELOP+TEST)
    parser.add_argument('--workers',type=int,default=5)
    p=parser.parse_args()
    if p.operation=='register': register()
    else:
        if p.operation in TEST:
            # The frozen candidate and primary assessment are written before opening any audit outcomes.
            frozen=read(D/'freeze'/'confirm.json')
            check(frozen['cohorts']==sha((BASE/'index.json').read_bytes()) and
                  frozen['policy_sha']==digest(frozen['policy']) and frozen['protocol']==sha((D/'protocol.md').read_bytes()),'freeze')
        anchor.run(p.operation,cases(p.operation),p.workers)
