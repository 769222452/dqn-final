"""Training-only diagnostic. Cross windows on matched subjects, never as a deployable oracle."""
from bench import *
import argparse, compare34 as cp, population, advance39, improve36, improve37, improve38, energy35

FAMILIES={'early':improve36.ARMS,'ramp':improve37.ARMS,'memory':improve38.ARMS,
          'advance':advance39.ARMS,'energy':energy35.DEFAULT}
def read_panel(g,kind):
    check(g in population.LEARN,'training group required')
    name=kind+'_'+g
    uid,r=verified(name,True)
    p=read(D/'runs'/name/'plan.json')
    check(p['reference']==verified(g)[0] and p['group']==g and
          {x['seed']+'_B'for x in p['tasks']}==set(r),'wrong anchors')
    arms=set(FAMILIES[kind])
    z={}
    for key,b in r.items():
        check(b['key']==key and key==b['seed']+'_B' and b['seed'] not in z,'duplicate row')
        check(arms==set(b['trials']),'incomplete coverage')
        m={}
        for a,v in b['trials'].items():
            if v['status']=='NOT_REACHED':
                check(v['adv'] is None,'no exposure')
                continue
            check((v['status']=='MEASURED' and v['adv']==v['G']-b['G']) or
                  (v['status']=='UNCHANGED' and v['adv'] is None and v['G']==b['G'] and v['hit']==b['hit']),
                  'invalid paired outcome')
            m[a]=v
        z[b['seed']]=m
    return uid,z

def paired(p,base,alt):
    same=[]
    for x in p:
        a=x['trials']
        if base not in a or alt not in a:continue
        z,w=a[base],a[alt]
        same.append(dict(seed=x['seed'],pair=x['pair'],short=int(x['cause']=='short'),
            I=x['I']['hit'],T=x['T']['hit'],B=z['hit'],J=w['hit'],G=w['G']-z['G'],
            up=int(w['hit']>z['hit']),down=int(w['hit']<z['hit']),new=int(w['violation']>z['violation'])))
    check(same,'no common exposure')
    return dict(reference=base,alternative=alt,n=len(same),
       **{k:sum(x[k] for x in same)for k in ('I','T','B','J','G','up','down','new')},
       previously_short=sum(x['short']for x in same),
       up_short=sum(x['short']*x['up']for x in same),down_short=sum(x['short']*x['down']for x in same),
       up_T_only=sum(x['up']for x in same if x['pair']=='01'),
       up_both_miss=sum(x['up']for x in same if x['pair']=='00'),
       down_I=sum(x['down']*x['I']for x in same))

def scan(g,all_options=False):
    p=cp.sample(g,raw=True)
    ids={g:verified(g)[0]}
    q={x['seed']:x for x in p}
    for x in p:x['trials']={}
    for k in (FAMILIES if all_options else ('early','ramp')):
        a,b=read_panel(g,k);ids[k]=a
        for s,r in b.items():
            check(not set(q[s]['trials'])&set(r),'colliding names')
            q[s]['trials'].update(r)
    root=D/'reports'/('opportunities_'+g)
    if not all_options:
        report=[paired(p,'catch',name) for name in improve36.ARMS]
        table(root/'different_feedback.csv',report)
        for r in report:print(*(r[k]for k in ('alternative','n','I','T','B','J','up','down','up_short','down_short')))
    else:
        comp=[paired(p,'lead_plain',name) for name in advance39.ARMS if name!='lead_plain']
        table(root/'same_feedback.csv',comp)
        report=[]
        for x in p:
            arms=x['trials']
            wins={k:set(v)&{a for a,z in arms.items()if z['hit']}for k,v in FAMILIES.items()}
            late=set().union(*(a for k,a in wins.items()if k!='advance'))
            direct=wins['advance']-{'lead_plain'}
            plain=bool('lead_plain'in wins['advance'])
            new=bool(direct and not x['I']['hit'] and not late and not plain)
            total=late|wins['advance']
            report.append(dict(seed=x['seed'],tile=x['tile'],direction=x['direction'],pair=x['pair'],cause=x['cause'],
                I=x['I']['hit'],T=x['T']['hit'],tested=len(arms),
                measured=sum(v['status']=='MEASURED'for v in arms.values()),
                n_success=len(total),later_success=int(bool(late)),plain=int(plain),early_success=int(bool(direct)),
                new_only_early=int(new),possible=int(bool(total or x['I']['hit'])),winning_arms=' '.join(sorted(total))))
        table(root/'all_options.csv',report)
        stats=[]
        for key in ('pair','cause','direction'):
            for v,a in cp.by(report,key).items():
                z={k:sum(r[k]for r in a)for k in ('I','T','tested','measured','later_success','plain','early_success','new_only_early','possible')}
                stats.append(dict(category=key,group=v,n=len(a),**z))
                if key=='pair':print(g,v,len(a),'later,ahead only,total',z['later_success'],z['new_only_early'],z['possible'])
        table(root/'by_group.csv',stats)
    save(root/('full.json' if all_options else 'two_windows.json'),
         dict(inputs=ids,scope='observed training combinations, not an achieved deployment policy',
              reader=sha(Path(__file__).read_bytes())))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='+',choices=population.LEARN)
    p.add_argument('--all',action='store_true')
    args=p.parse_args()
    for g in args.groups:scan(g,args.all)
