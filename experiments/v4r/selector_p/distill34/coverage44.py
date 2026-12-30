"""Post hoc reachability of measured options in the training bank, without deployment claims.

Keep one row per case. A success in any alternative is direct positive evidence
of feasibility on that simulator instance. Failure of all options is inconclusive.
"""
from bench import *
import population, phase39, clock39, windows39, compare34 as cp, argparse
from collections import Counter

BASE=('energy','memory','early','ramp')
ORDER=BASE+('clock','advance','phase')
PROGRAMS=dict(windows39.FAMILIES,clock=clock39.ARMS,phase=phase39.ARMS)

def summarize(one,menus):
    keys=list(menus)
    check(keys==list(ORDER[:len(keys)]) and keys[-1] in ('advance','phase'),'menu order')
    before=one['I']
    z=dict(seed=one['seed'],tile=one['tile'],pair=one['pair'],direction=one['direction'],
           cause=one['cause'],I=before['hit'],T=one['T']['hit'],I_d=before['d'],I_v=before['v'])
    observed=Counter();hits=[];base=bool(before['hit'])
    for k,v in menus.items():
        wins=[]
        for a,t in sorted(v.items()):
            status=t['status'];observed[status]+=1
            if status=='NOT_REACHED':
                check(t['adv'] is None,'missing label')
                continue
            if status=='UNCHANGED':
                check(t['adv'] is None and t['G']==before['G'] and t['hit']==before['hit'],'unchanged action')
                continue
            check(status=='MEASURED' and t['adv']==t['G']-before['G'] and math.isfinite(t['adv']),'paired outcome')
            observed['positive' if t['adv']>0 else 'negative' if t['adv']<0 else 'zero']+=1
            if t['hit']:wins.append(a)
        z[k+'_eligible']=int(bool(v))
        z[k+'_wins']=len(wins)
        z[k+'_added']=int(bool(wins)and not base)
        z[k+'_independent']=int(bool(wins)and not before['hit'])
        hits.extend(k+'/'+a for a in wins)
        base=base or bool(wins)
    check(observed['MEASURED']==sum(observed[k]for k in ('positive','negative','zero')),'advantage counts')
    check(int(before['hit'])+sum(z[k+'_added']for k in keys)==int(base),'nested upper bound')
    return dict(**z,**{k:observed[k]for k in ('NOT_REACHED','UNCHANGED','MEASURED','positive','negative','zero')},
              found=int(base),winners=' '.join(hits))

def report(g,phase=True):
    check(g in population.LEARN,'no audit or validation')
    uid,anchors=cp.source(g,True)
    rows=cp.sample(g,raw=False)
    ids={g:uid};menus={}
    steps=ORDER if phase else ORDER[:-1]
    for k in steps:
        name=k+'_'+g
        run,items=verified(name,True)
        p=read(D/'runs'/name/'plan.json')
        check(p['group']==g and p['reference']==uid and {x['seed']+'_B'for x in p['tasks']}==set(items),
              'anchor binding '+name)
        ids[name]=run
        menus[k]={}
        for key,b in items.items():
            s=b['seed']
            check(s+'_B'==key and s not in menus[k] and set(b['trials'])==set(PROGRAMS[k]),'wrong actions')
            check(all(b[f]==anchors[s+'_I'][f] for f in ('hit','G','d','v','time','violation')),'incorrect baseline')
            menus[k][s]=b['trials']
    z=[summarize(x,{k:m.get(x['seed'],{})for k,m in menus.items()})for x in rows]
    root=D/'reports'/('cover44_'+g+(''if phase else '_from432'))
    table(root/'cases.csv',z)
    results=[]
    for field in ('all','pair','direction','cause'):
        for label,block in ({'all':z} if field=='all' else cp.by(z,field)).items():
            cols=['I','T','NOT_REACHED','UNCHANGED','MEASURED','positive','negative','zero','found']
            cols.extend(k+'_'+f for k in steps for f in ('eligible','independent','added'))
            answer=dict(by=field,label=label,n=len(block),**{c:sum(q[c]for q in block)for c in cols})
            results.append(answer)
            if field=='pair':print(g,label,'cases',len(block),'with any hit',answer['found'],
                  'incremental clock,lead,phase',*(answer[k+'_added']for k in steps[len(BASE):]))
    table(root/'groups.csv',results)
    save(root/'source.json',dict(inputs=ids,order=steps,script=sha(Path(__file__).read_bytes()),
             interpretation='observed solutions only, adding families in the stated order; no deployment estimate'))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('groups',nargs='+',choices=population.LEARN)
    ap.add_argument('--without-phase',action='store_true')
    args=ap.parse_args()
    for g in args.groups:report(g,not args.without_phase)
