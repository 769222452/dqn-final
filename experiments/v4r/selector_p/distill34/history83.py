"""Audit whether a more selective opposing correction has fully evaluated precedents."""
from audit81 import *
import reserve83 as new
from moments79 import Indicator
AREA=ROOT/'reserve83'

def recipe(mode='any'):
    cfg=dict(read(BOX/'recipes.json')['K']['config'],mode=mode)
    return dict(version=83,config=new.config(**cfg))

def actor83(rc):
    m=pulse76.verify_parent(read(D/'freeze/confirm.json'))
    return new.actor(timed39.actor(m),m,rc['config'])

def check_candidate():
    pre=read(sc.AREA/'probe_seal.json')
    p,meta,v=load76('probe')
    check(meta['records']==pre['records'] and
          pre['casebook']==sha((sc.AREA/'diagnostic.csv').read_bytes()),'probe seal')
    rec=recipe()
    a=actor83(rec)
    theta=rec['config']['upper']
    k={u['seed']:u for u in readt(BOX/'hist.csv')}
    y=[];partial=[]
    # If the *first* original trigger is not a burden arm, the two
    # algorithms are identical by construction. Otherwise verify the
    # complete new action history on the stored A trajectory before use.
    mask=readt(sc.AREA/'mask.csv')
    for r in mask:
        s=r['seed'];base=k[s]
        trial=r['first']
        if not trial.endswith('_down'):continue
        z=Indicator(*(float(r[k]) for k in Indicator._fields))
        if not new.burden(z,float(r['q']),theta):continue
        u=v[s]['A']
        check(not base['early'],'conflicting pulses')
        diff=deploy78.replay(u['obs'],a,a)
        # Strict equality of both plan sequence and program memory.
        check(diff['step']is None and audit_obs(u,a)==trial,'requires fresh flight '+s)
        ref=subset(base,'K')
        addition=dict(group=r['group'],seed=s,tile=r['tile'],arm=trial,early_loss=z.late,spread=z.spread,
            K=z.K,future=z.future,pressure=float(r['q']),old=ref['hit'],alt=u['hit'],
            gain=u['G']-ref['G'],new_violation=int(u['violation']>ref['violation']),
            new_early=int(u['time']<1200<=ref['time']),proof=u['sequence'])
        y.append(addition)
    for g in ('learn',*sc.OLD):
        rr=[r for r in y if r['group']==g]
        d=dict(group=g,n=len(rr),rescued=sum(r['old']<r['alt']for r in rr),
         lost=sum(r['old']>r['alt']for r in rr),new_violation=sum(r['new_violation']for r in rr),
         new_early=sum(r['new_early']for r in rr),gain=sum(r['gain']for r in rr))
        print(d)
        partial.append(d)
    table(AREA/'replay.csv',y)
    save(AREA/'replay_seal.json',dict(recipe=rec,study=p['name'],code=sha((D/'reserve83.py').read_bytes()),
       source=pre['records'],extra=digest(y),summary=partial))
if __name__=='__main__':check_candidate()
