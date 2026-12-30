"""Registered fit-only diagnostic. Only existing complete program outcomes are compared."""
from pathlib import Path
import math
from collections import Counter
import numpy as np
from bench import D, read, readt, save, sha, check, table, digest

ORIGIN=D/'reports/inputs75'
OUT=D/'reports/early75'
FAMILIES=('phase','advance')
MODES=('global','local','protected')
FLAGS=('unsafe','early','reject')


def status(r):
    y=dict(G=float(r['G']),**{k:int(r[k]) for k in ('hit',)+FLAGS})
    check(math.isfinite(y['G']) and all(y[k]in(0,1)for k in ('hit',)+FLAGS),'outcome')
    check(not y['hit'] or all(not y[k]for k in FLAGS),'unsafe success')
    return y


def parent_key(outer,fold):
    return str(outer) if outer==fold else '-'.join(map(str,sorted((outer,fold))))


def load():
    rec=read(ORIGIN/'receipt.json')
    check(sha((D/'EARLY75_ZH.md').read_bytes())==rec['registration'] and
          sha((D/'inputs75.py').read_bytes())==rec['code'],'changed preregistration')
    check(all(sha((ORIGIN/f).read_bytes())==v for f,v in rec['files'].items()),'input hash')
    arm=read(ORIGIN/'early.json')
    refs=readt(D/'reports/opportunity72/cases.csv')
    check(rec['support']['available']==sha((D/'reports/opportunity72/cases.csv').read_bytes()),
          'source drift')
    base={r['seed']:dict(tile=r['tile'],fold=int(r['fold']),I=int(r['I']),T=int(r['T']),
                         found=int(r['observed_success']),other=int(r['other_diagnostic_success']),
                         original=int(r['J']),source=r['source'])for r in refs}
    check(set(base)==set(arm) and len(arm)==len(refs)==868,'coverage')
    parents={}
    for x in readt(ORIGIN/'parents.csv'):
        s=x['seed'];i=int(x['fold']);key=(s,x['exclude'])
        check(key not in parents and base[s]['fold']==i and str(i)in x['exclude'].split('-'),'label key')
        parents[key]=status(x)
    check(set(parents)=={(s,parent_key(i,x['fold']))for s,x in base.items()for i in range(5)},
          'missing nested parent')
    check(all(parents[s,str(x['fold'])]['hit']==x['original'] for s,x in base.items()),'score drift')
    return arm,base,parents


def adverse(a,j):
    return any(a[k]>j[k] for k in FLAGS)


def training(base,parent,arms,i,family):
    tr=[]
    for s,x in base.items():
        if x['fold']==i or family not in arms[s]:continue
        m=arms[s][family]
        tr.append(dict(tile=x['tile'],obs=m['obs'],outcomes=m['actions'],
                       ref=parent[s,parent_key(i,x['fold'])]))
    check(len(tr)>0 and all(len(r['obs'])==30 and len(r['outcomes'])==6 and
          set(r['outcomes'])==set(tr[0]['outcomes'])for r in tr),'incomplete choices')
    check(not {x['tile']for x in tr}&{x['tile']for x in base.values()if x['fold']==i},'tile overlap')
    return tr


def neighborhood(tr,obs):
    # Neither parent outcome nor intervention success participates in distance or ties.
    v=np.asarray([r['obs']for r in tr],dtype=float)
    u=np.asarray(obs,dtype=float)
    check(v.ndim==2 and u.shape==v.shape[1:] and np.isfinite(v).all()and np.isfinite(u).all(),'features')
    use=np.ptp(v,axis=0)>0.
    if not np.any(use):return []
    scales=np.std(v[:,use],axis=0)
    check(np.all(scales>0.),'unstable scale')
    dist=(((v[:,use]-u[use])/scales)**2).sum(axis=1)
    pick={}
    for ix in sorted(range(len(tr)),key=lambda k:(float(dist[k]),tr[k]['tile'],tuple(tr[k]['obs']))):
        r=tr[ix]
        if r['tile']not in pick:pick[r['tile']]=r
        if len(pick)==7:break
    return list(pick.values()) if len(pick)==7 else []


def evaluate(neighbors,protect):
    if not neighbors:return None
    if protect:
        check(len(neighbors)==7==len({r['tile']for r in neighbors}),'replicate leverage')
    best=None
    for k in sorted(neighbors[0]['outcomes']):
        pairs=[(status(r['outcomes'][k]),status(r['ref']))for r in neighbors]
        delta=math.fsum(a['G']-j['G'] for a,j in pairs)/len(pairs)
        plus=sum(a['hit']>j['hit']for a,j in pairs)
        minus=sum(a['hit']<j['hit']for a,j in pairs)
        danger=sum(adverse(a,j)for a,j in pairs)
        if protect and (plus<2 or minus or danger): continue
        if delta>0 and (not best or delta>best['estimate']):
            best=dict(arm=k,estimate=delta,train_gain=plus,train_loss=minus,train_risk=danger,
                      support=len(pairs))
    return best


def decide(knowledge,current,mode):
    check(mode in MODES,'registered modes')
    for f in FAMILIES:
        if f not in current:continue
        tr=knowledge[f]
        pool=tr if mode=='global'else neighborhood(tr,current[f]['obs'])
        pick=evaluate(pool,mode=='protected')
        if pick:return f,pick
    return 'J',dict(arm='J',estimate=None,train_gain=None,train_loss=None,train_risk=None,support=0)


def describe(s,x,j,arm,mode,family,pick):
    a=j if family=='J' else status(arm[family]['actions'][pick['arm']])
    win=int(a['hit']>j['hit']);lost=int(a['hit']<j['hit'])
    old=int(x['I']or x['T'])
    return dict(seed=s,mode=mode,family=family,**pick,**x,hit=a['hit'],G=a['G'],J=j['hit'],
             G_J=j['G'],switched=int(family!='J'),win=win,lost=lost,old_gained=win*old,
             old_lost=lost*old,gain_T_only=win*x['T']*(1-x['I']),rescued_gap=win*x['other'],
             double_gain=win*(1-old),double_lost=lost*(1-old),new_bad=int(adverse(a,j)),
             **{'new_'+k:int(a[k]>j[k])for k in FLAGS})


def summary(q,group):
    check(len(q)==len({r['seed']for r in q})>0 and len({r['mode'] for r in q})==1,'invalid partition')
    total={k:sum(r[k] for r in q) for k in ('J','hit','switched','win','lost','old_gained','old_lost',
          'gain_T_only','rescued_gap','double_gain','double_lost','new_bad','new_unsafe','new_early','new_reject')}
    check(total['hit']-total['J']==total['win']-total['lost'] and
          total['old_gained']+total['double_gain']==total['win'] and
          total['old_lost']+total['double_lost']==total['lost'],'gain accounting')
    net=[sum(z['win']-z['lost'] for z in q if z['fold']==f)for f in range(5)]
    return dict(group=group,mode=q[0]['mode'],n=len(q),**total,net=total['win']-total['lost'],
        delta_G=math.fsum(r['G']-r['G_J']for r in q)/len(q),positive_folds=sum(a>0 for a in net),
        picked144=sum(r['family']=='phase'for r in q),picked432=sum(r['family']=='advance'for r in q))


def eligible(r):
    return bool(r['mode']=='protected' and r['group']=='all' and r['net']>=0 and r['delta_G']>=0
                and r['old_gained']>0 and r['old_lost']==0 and r['new_bad']==0 and r['positive_folds']>=2)


def main():
    arms,base,parent=load()
    rows=[]
    for i in range(5):
        knowledge={f:training(base,parent,arms,i,f)for f in FAMILIES}
        for s,x in base.items():
            if x['fold']!=i:continue
            # At inference the only supplied observations belong to the two available timepoints.
            # The second is accessed only if no action was chosen at the first.
            current={f:dict(obs=q['obs']) for f,q in arms[s].items()}
            for mode in MODES:
                f,pick=decide(knowledge,current,mode)
                rows.append(describe(s,x,parent[s,str(i)],arms[s],mode,f,pick))
    report=[]
    for mode in MODES:
        rt=[r for r in rows if r['mode']==mode]
        full=summary(rt,'all')
        check(full['n']==868 and full['J']==743,'training population')
        report.append(full)
        for f in range(5):report.append(summary([r for r in rt if r['fold']==f],f'fold_{f}'))
        for p in ('00','01','10','11'):
            report.append(summary([r for r in rt if str(r['I'])+str(r['T'])==p],f'pair_{p}'))
        print(mode,*(full[k] for k in ('hit','switched','win','lost','old_gained','old_lost','delta_G','new_bad')))
    approved=any(eligible(v)for v in report)
    data={'cases.csv':rows,'summary.csv':report}
    for k,v in data.items():table(OUT/k,v)
    save(OUT/'receipt.json',dict(fit_only=True,advance=approved,code=sha(Path(__file__).read_bytes()),
         source=sha((ORIGIN/'receipt.json').read_bytes()),files={k:sha((OUT/k).read_bytes())for k in data}))
    print('advance',approved)


if __name__=='__main__':main()
