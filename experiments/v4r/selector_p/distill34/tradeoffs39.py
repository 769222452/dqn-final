"""Retrospective training diagnostics only. Report arm coverage separately from student choices."""
from bench import *
import bank37, compare34 as cmp, population, return37, evaluate34
import argparse

def block(x):
    pair=x['pair']
    if pair=='ST':return 'shared'
    if pair=='S-':return 'student_only'
    if pair=='-T':return 'teacher_only'
    check(pair=='--','pair code')
    return 'both_miss'

def material(name):
    f=D/'reports'/name
    h=read(f/'selection.json')
    check(h['source']==evaluate34.codebook(return37.SOURCES+('screen37',)),'wrong selector source')
    check(set(h['groups'])<=set(population.LEARN),'diagnostic cohorts')
    rows={x['seed']:x for grp in h['groups'] for x in cmp.sample(grp,raw=False)}
    expected={'energy_'+s for s in h['groups']}
    a=readt(f/'measured_options.csv')
    ids={r['seed']:r for r in a}
    check(set(ids)==set(rows) and len(a)==len(ids),'incomplete ceiling')
    actions=bank37.clock(h['spec'])
    z=readt(f/'crossfit.csv')
    by={};folds={}
    for x in z:
        s=x['seed'];k=x['method'];n=x['choice'];r=rows[s]
        check(x['run'] in expected and r['tile']==x['tile'],'run')
        check(k not in by or s not in by[k],'repeated outcome')
        by.setdefault(k,{})[s]=x
        if x['fold']!='fixed':
            check(folds.setdefault(x['tile'],x['fold'])==x['fold'],'divided tile')
        for j in ('I','T','J','gain','loss','early','unsafe','observed'):x[j]=int(x[j])
        pair=''.join(c if x[j]else '-' for j,c in zip('IT','ST'))
        check(pair==x['pair'] and x['I']==r['I']['hit'] and x['T']==r['T']['hit'],'anchor mismatch')
        check(x['J']-x['I']==x['gain']-x['loss'] and x['gain']+x['loss']<=1,'gain')
        check(int(ids[s]['possible'])>=x['J'],'ceiling')
        check(n in actions or n=='I','unreported action')
        x.update(clock=48*actions[n] if n!='I' else 0,base_chance=int(ids[s]['possible']),
           matched=block(x),cause=r['cause'],direction=r['direction'])
    check(set(by)==set(h['settings'])|{'constant_'+k for k in actions},'arm ledger')
    for k,sub in by.items():
        check(set(sub)==set(rows),'denominator')
        for s,x in sub.items():
            key=x['choice']
            if key=='I':
                check(x['J']==x['I'] and float(x['gain_G'])==0.,'unchanged')
            else:
                q=by['constant_'+key][s]
                check(q['choice']==key and all(q[h]==x[h]for h in ('J','d1','v1','gain_G','observed','unsafe','early')),
                     'selection differs from measured outcome')
    return rows,by,h

def stats(rs):
    return dict(n=len(rs),I=sum(r['I']for r in rs),T=sum(r['T']for r in rs),J=sum(r['J']for r in rs),
         gains=sum(r['gain']for r in rs),losses=sum(r['loss']for r in rs),
         possible=sum(r['base_chance'] for r in rs),
         selected=sum(r['choice']!='I' for r in rs),observed=sum(r['observed']for r in rs),
         bypassed=sum(not r['I'] and r['base_chance'] and r['choice']=='I'for r in rs),
         wrong_choice=sum(not r['I'] and r['base_chance'] and r['choice']!='I' and not r['J']for r in rs),
         no_known_rescue=sum(not r['base_chance']for r in rs),
         new_harm=sum(bool(r['early'] or r['unsafe'])for r in rs),
         dG=float(np.mean([float(r['gain_G']) for r in rs])))

def recovery_matrix(by,selectors):
    # Compare *the same* outcomes after the fact. Never deploy an oracle.
    z=[]
    simple=sorted(k for k in by if k.startswith('constant_'))
    names=simple+sorted(selectors)
    for u in names:
        for v in names:
            if u==v:continue
            pairs=[(x,by[v][s]) for s,x in by[u].items()]
            z.append(dict(reference=u,alternative=v,
                alt_new_success=sum(not a['I'] and not a['J'] and b['J'] for a,b in pairs),
                alt_recovers_lost=sum(a['loss'] and b['J']for a,b in pairs),
                alt_only_teacher_gain=sum(not a['I'] and a['T'] and not a['J'] and b['J']for a,b in pairs),
                alt_only_joint_miss_gain=sum(not a['I'] and not a['T'] and not a['J'] and b['J']for a,b in pairs),
                alt_harms=sum(a['J'] and not b['J'] for a,b in pairs)))
    return z

def report(name):
    rows,by,h=material(name)
    out=D/'reports'/name/'tradeoffs'
    groups=[]
    for k,z in sorted(by.items()):
        rows0=list(z.values())
        for j in ('cause','matched','direction','run'):
            for c,rs in cmp.by(rows0,j).items():
                groups.append(dict(method=k,stratum=j,value=c,**stats(rs)))
        if k in h['settings']:
            for j in ('choice','clock'):
                for c,rs in cmp.by(rows0,j).items():
                    groups.append(dict(method=k,stratum=j,value=c,**stats(rs)))
            for j in ['teacher_only','both_miss']:
                r=[q for q in rows0 if q['matched']==j]
                if not r:continue
                n=stats(r)
                check(n['J']+n['bypassed']+n['wrong_choice']+n['no_known_rescue']==len(r),'rescue partition')
                print(k,j,'recovered / bypassed / wrong choice / no known rescue',n['J'],n['bypassed'],n['wrong_choice'],n['no_known_rescue'])
    table(out/'breakdown.csv',groups)
    table(out/'complementarity.csv',recovery_matrix(by,h['settings']))
    save(out/'identity.json',dict(n=len(rows),entry=sha(Path(__file__).read_bytes()),
        inputs={f:sha((out.parent/f).read_bytes())for f in ('selection.json','measured_options.csv','crossfit.csv')},
        use='fit-only, auxiliary calibration shared across folds'))

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('screens',nargs='+')
    for name in arg.parse_args().screens:report(name)
