"""Diagnostic sensitivity at fixed times. No learned policy is selected here."""
from results76 import *
from collections import defaultdict

def anchor(out):
    x=verified('eval_confirm_confirm')
    screen=readt(D/'reports/attribution56/cases.csv')
    for s,r in out.items():
        b=r['J']
        if s+'_J' in x[1]:
            y=unpack(x[0],s+'_J',x[1][s+'_J']['sha'])
            check(row(y)=={k:b[k] for k in row(y)},'changed endpoint')
            check(digest([y['data'][k]for k in ('plans','requests','execution','steps')])==b['sequence'],
                  'parent replay drift')
        else:
            a,=[t for t in screen if t['seed']==s and t['role']=='confirm']
            check(all(abs(float(a[k])-b[k])<1e-6 for k in ('hit','d','v','G','time','margin','switch','violation')),
                  'cross platform drift')

def summarize():
    spec,rec,out=load76('scout',True)
    anchor(out)
    groups=read(ROOT/'scout_groups.json')
    main={k for k in groups if groups[k].startswith('missed_')}
    pos={k for k in groups if groups[k] in ('retained','recovered')}
    check(len(main)==8 and len(pos)==16,'subjects')
    arms=spec['arms']
    check(arms==pulse76.menu(),'scope')
    name=ROOT/'sensitivity'
    compact=[]
    by_arm=[]
    by_case=[]
    for arm in arms:
        recov=[s for s in sorted(main)if out[s][arm]['hit']]
        losses=[s for s in sorted(pos)if not out[s][arm]['hit']]
        q=summary([(r['J'],r[arm]) for r in out.values()])
        by_arm.append(dict(arm=arm,rescued8=len(recov),lost16=len(losses),
            lost_kept=sum(groups[s]=='retained'for s in losses),lost_gained=sum(groups[s]=='recovered'for s in losses),
            wins=' '.join(recov),losses=' '.join(losses),**q))
    for s in sorted(out):
        r=out[s]
        wins=[a for a in arms if r[a]['hit']]
        fails=[a for a in arms if r[a]['violation']]
        row0=dict(seed=s,group=groups[s],J=r['J']['hit'],Jq=r['J']['q_peak_kpa'],Jd=r['J']['d'],Jv=r['J']['v'],
               Jtime=r['J']['time'],hit_arms=len(wins),unsafe_arms=len(fails),
               effective_times=' '.join(str(48*t) for t in pulse76.TIMES if any('p%d_%s'%(t,k)in wins for k in pulse76.KINDS)),
               safe_outcomes=' '.join(wins))
        for a in arms:
            b=r[a]
            compact.append(dict(seed=s,group=groups[s],arm=a,**{k:b[k]for k in
                 ('hit','G','d','v','violation','time','reason','q_peak_kpa','switch','intervention','trigger')},
                 **compare(r['J'],b)))
        by_case.append(row0)
    by_t=[]
    for t in pulse76.TIMES:
        names=['p%d_%s'%(t,k)for k in pulse76.KINDS]
        by_t.append(dict(seconds=48*t,oracle8=sum(any(out[s][a]['hit']for a in names)for s in main),
               **{k+'_rescued':sum(out[s][a]['hit']for s in main)for k,a in zip(pulse76.KINDS,names)},
               **{k+'_lost':sum(1-out[s][a]['hit']for s in pos)for k,a in zip(pulse76.KINDS,names)},
               any_unsafe=sum(out[s][a]['violation']for a in names for s in groups)))
    for k,rows in [('cases',by_case),('arms',by_arm),('timing',by_t),('ledger',compact)]:
        table(name/(k+'.csv'),rows)
    save(name/'summary.json',dict(registry=digest(spec),bundled=rec,coverage=len(out),main=len(main),
        matched=len(pos),hit_before=sum(r['J']['hit']for r in out.values()),
        available8=sum(any(r['hit']for r in out[s].values())for s in main),
        available_pulse8=sum(any(out[s][k]['hit']for k in arms if k.startswith('p'))for s in main),
        candidate_count=len(arms)-1,role=spec['role'],source=sha(Path(__file__).read_bytes())))
    print('time oracle  ease +/- load +/- up +/- down +/- unsafe')
    for q in by_t:
        print(q['seconds'],q['oracle8'],*(str(q[k+'_rescued'])+'/'+str(q[k+'_lost'])for k in pulse76.KINDS),q['any_unsafe'])
    for r in by_case:
        if not r['J']:print(r['seed'],r['hit_arms'],r['unsafe_arms'],r['effective_times'])
if __name__=='__main__':summarize()
