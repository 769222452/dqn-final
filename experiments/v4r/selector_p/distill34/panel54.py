"""Separately registered n=544 pilot. Does not edit or read any outcome of P34 audit groups."""
from bench import *
import re, population, evaluate34 as ev, freeze53

HOME=D/'supplement54'
ARMS=('physical','hold460','late768','soft912')
START=764540000
N=544
def freeze_simple():
    b=ev.artifact('physical')
    check(b['entry']=='schedule39','wrong priority')
    model=dict(priority=b['policy'],tick=19,arm='soft')
    return ev.freeze('soft912',model,'fixed39',sorted(set(b['modules'])|{'fixed39'}),b['training'],
        dict(parent=digest(b),role='fixed late feedback comparator, not for audit',
             protocol=sha((D/'PILOT54_ZH.md').read_bytes()),script=sha(Path(__file__).read_bytes())))

def generate():
    grid=read(population.BASE/'index.json')['grid']
    check(len(grid)==136,'grid')
    rng=np.random.default_rng([2026123005,START])
    ans=[]
    for j in range(4):
        for t in rng.permutation(sorted(grid)):
            i,k=map(int,re.fullmatch(r'x(-?\d+)y(-?\d+)',t).groups())
            a,b=rng.uniform(size=2)
            s=str(START+len(ans))
            x=normalized(dict(seed=s,task='cv17_fit_'+s+'_0',split='fit',tile=str(t),
                      target_range_km=round(2187.5+12.5*(i+a),8),target_speed_mps=round(1325+25*(k+b),8)))
            ans.append(dict(**x,rep=j,direction=grid[t],source='supplement54'))
    return ans

def independent(xs,earlier):
    old={str(x['seed'])for x in earlier}
    points={(float(x['target_range_km']),float(x['target_speed_mps'])) for x in earlier}
    for x in xs:
        y=x['target_range_km'],x['target_speed_mps']
        check(x['seed'] not in old and y not in points,'scenario or target reused')
        old.add(x['seed']);points.add(y)

def registry():
    freeze53.check_pair()
    earlier=population.old()
    for k in population.LEARN+population.DEVELOP+population.TEST:earlier+=population.cases(k)
    xs=generate()
    independent(xs,earlier)
    check(len(xs)==N and set(Counter(x['tile']for x in xs).values())=={4},'strata')
    files={k:digest(ev.artifact(k)) for k in ARMS}
    return dict(tasks=xs,models=files,roles=['I','T',*ARMS],first=START,
                registration=sha((D/'PILOT54_ZH.md').read_bytes()),code=sha(Path(__file__).read_bytes()),
                teacher_policy=ev.artifact('physical')['binding']['teacher'],earlier=digest(earlier))

def conditions():
    f=D/'reports/contrast53'
    info=read(f/'receipt.json')
    tab=f/'comparison.csv'
    check(sha(tab.read_bytes())==info['files'][tab.name] and info['actors']['late768']==digest(ev.artifact('late768')),
          'wrong evidence')
    pairs=[q for q in readt(f/'pairs.csv')if q['after']=='late768'and q['before']=='physical']
    check(sha((f/'pairs.csv').read_bytes())==info['files']['pairs.csv'] and
          len(pairs)==len({q['seed']for q in pairs})==868,'training comparison')
    def add(k,group=None):return sum(int(r[k])for r in pairs if group is None or r['group']==group)
    total=add('won')-add('lost')
    fresh=add('won','fresh_fit')-add('lost','fresh_fit')
    harm=add('new_unsafe')+add('new_early')+add('new_reject')
    loss=sum(r['lost']=='1' and r['I']=='1' for r in pairs)
    proofs=[]
    for k in population.LEARN:
        p=D/'reports/check_soft912'/(k+'.json')
        audit=read(p)
        check(audit['file']==digest(ev.artifact('soft912')) and audit['n']==len(population.cases(k)),'soft audit')
        proofs.append(sha(p.read_bytes()))
    return dict(ok=total>0 and fresh>=0 and not (harm or loss),training_net=total,fresh_net=fresh,
                harmed=harm,new_losses_on_original=loss,simple=proofs,paired=sha((f/'receipt.json').read_bytes()))

if __name__=='__main__':
    if sys.argv[1]=='register':
        freeze_simple()
        q=registry()
        save(HOME/'design.json',q)
        print('registered',len(q['tasks']),digest(q))
    elif sys.argv[1]=='check':
        check(read(HOME/'design.json')==registry(),'design altered')
        g=conditions()
        save(HOME/'permission.json',g)
        print('PILOT54',g)
    else: raise ValueError('stage')
