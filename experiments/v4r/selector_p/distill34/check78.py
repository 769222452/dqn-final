"""Review replay counts. A policy change requires real execution before any effectiveness claim."""
from results76 import *
import timed39,deploy78 as dp, population
from collections import Counter

def replay(g,cfg,fp=None):
    m=pulse76.verify_parent(read(D/'freeze/confirm.json'));j=timed39.actor(m);actor=dp.actor(j,m,cfg,fp)
    if g=='learn':
        p,stamp,data=load76(g)
        iterator=((s,b['J']['obs'],b['J'])for s,b in data.items())
    else:
        check(g in ('confirm','focus_confirm','archive'),'historical study only')
        uid,items=verified('eval_confirm_'+g)
        iterator=((k[:-2],dp.data(unpack(uid,k,r['sha'])),r)for k,r in items.items())
    result=[]
    for s,raw,r in iterator:
        d=dp.replay(raw,actor,j)
        result.append(dict(seed=s,tile=r['tile'],original_hit=r['hit'],violation=r['violation'],
            reason=r['reason'],d=r['d'],v=r['v'],time=r['time'],step=d['step'],marker=d['marker'],
            before=d['role'],after=d['new']))
    return result

def run(groups,tag,cfg,fp=None):
    check(re.fullmatch('[a-z0-9_]+',tag),'tag')
    for group in groups:
        rows=replay(group,cfg,fp)
        dest=ROOT/'impact'/tag
        table(dest/(group+'.csv'),rows)
        save(dest/'settings.json',dict(cfg=cfg,weights=fp))
        sel=[r for r in rows if r['step']is not None]
        print(group,len(rows),'changed',len(sel),'on parent successes',sum(r['original_hit']for r in sel),
              'on parent violation',sum(r['violation']for r in sel),dict(Counter(r['step'] for r in sel)),flush=True)
if __name__=='__main__':run(sys.argv[1:],'guard77',dp.config())
