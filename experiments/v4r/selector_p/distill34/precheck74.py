"""Paired tradeoffs for earlier programs, diagnostic only, training data only.

Each alternative replaces a full continuation from its verified trigger. Never
splice its prefix onto the unchanged J suffix or assume unmeasured outcomes.
"""
from collections import Counter
from pathlib import Path
from math import fsum
from bench import D, check, read, readt, sha, digest, verified, unpack, row, save, table

ROOT=D/'reports'
DEST=ROOT/'precheck74'
FAMILIES={'phase':144,'advance':432}
NAMES=('historical','rescue_fit','fresh_fit')


def source():
    def load(name):
        p=ROOT/name
        sig=read(p/'receipt.json')['files']['cases.csv']
        check(sig==sha((p/'cases.csv').read_bytes()),'source hash')
        return readt(p/'cases.csv'),sig
    base,one=load('opportunity72')
    support,two=load('support67')
    score=[z for z in support if z['policy']=='timing']
    left={r['seed']:r for r in base};right={r['seed']:r for r in score}
    check(len(left)==len(right)==len(base)==len(score)==868 and set(left)==set(right),'join')
    for s,x in left.items():
        z=right[s]
        check((x['J'],x['pattern'],x['fold'],x['tile'],x['selected'])==
              (z['hit'],z['pattern'],z['fold'],z['tile'],z['action']),'selector')
        x.update(JG=float(z['G']),Junsafe=int(z['unsafe']),Jearly=int(z['early']),Jreject=int(z['reject']))
    return left,dict(available=one,held=two)


def equality(base,alt,t):
    check(t in FAMILIES.values() and base['restart_s']==0 and alt['restart_s']==t,'restart')
    j=t//48
    check(base['decisions'][:j]==alt['decisions'][:j] and
          all(base['decisions'][j][k]==alt['decisions'][j][k] for k in ('t','obs','state_sha256','prev','base')),
          'decision mismatch')
    check(base['decisions'][j]['t']==t,'trigger')
    for k,stride in (('steps',3),('requests',12)):
        check(len(base['data'][k])>=t//stride and
              base['data'][k][:t//stride]==alt['data'][k][:t//stride],'history')
    x,y=(v['data']['row']for v in (base,alt))
    check(all(x[k]==y[k]for k in ('case_id','scenario_id','target_range_km','target_speed_mps','seed')),
          'case')


def item(x,family,arm,alt):
    j=int(x['J']);a=alt['hit'];I=int(x['I']);T=int(x['T'])
    check(j in (0,1) and a in (0,1) and x['pattern']==str(I)+str(T),'labels')
    lost=int(j>a)
    return dict(seed=x['seed'],tile=x['tile'],source=x['source'],fold=x['fold'],pattern=x['pattern'],
                family=family,start=FAMILIES[family],arm=arm,choice=x['selected'],
                I=I,T=T,J=j,A=a,selected_G=x['JG'],G=alt['G'],delta=alt['G']-x['JG'],
                gain=int(a>j),loss=lost,loss_common=lost*I*T,loss_held_I=lost*I,
                loss_held_T=lost*T,loss_union=lost*int(I or T),loss_both_failed=lost*(1-I)*(1-T),
                gain_T_only=int(a>j and T and not I),gain_common=int(a>j and T and I),
                gain_no_late=int(a and not int(x['observed_success'])),
                gain_T_no_late=int(a and T and not int(x['observed_success'])),
                new_unsafe=int(alt['violation']>x['Junsafe']),
                new_early=int(alt['time']<1200 and not x['Jearly']),
                new_reject=int(alt['reason']in ('EXECUTION_REJECTED','CERTIFICATION_REJECTED')and not x['Jreject']))


def group(vals):
    check(len(vals)>0 and len({r['seed']for r in vals})==len(vals),'identity')
    arm=vals[0]['arm'];family=vals[0]['family']
    check(all(r['family']==family and r['arm']==arm for r in vals),'arm')
    cols=('I','T','J','A','gain','loss','loss_common','loss_held_I','loss_held_T','loss_union',
          'loss_both_failed','gain_T_only','gain_common','gain_no_late','gain_T_no_late',
          'new_unsafe','new_early','new_reject')
    totals={c:sum(r[c]for r in vals)for c in cols}
    check(totals['gain']-totals['loss']==totals['A']-totals['J'] and
          totals['loss_union']+totals['loss_both_failed']==totals['loss'],'pair counts')
    return dict(family=family,arm=arm,n=len(vals),**totals,net=totals['gain']-totals['loss'],
           delta_G=fsum(r['delta']for r in vals)/len(vals),
           n_tiles=len({r['tile']for r in vals}),gain_tiles=len({r['tile']for r in vals if r['gain']}),
           loss_tiles=len({r['tile']for r in vals if r['loss']}))


def inventory(family,src,ids):
    vals=[];seen=set();arms=None
    for g in NAMES:
        tag=family+'_'+g
        parent,items=verified(g)
        uid,records=verified(tag)
        ids[tag]=uid
        plan=read(D/'runs'/tag/'plan.json')
        check(plan['reference']==parent and plan['entry']*plan['clock']==FAMILIES[family]
              and set(records)=={s+'_B'for s in plan['programs']},'program panel')
        for s,names in plan['programs'].items():
            x=src[s];key=s+'_B'
            check(s not in seen and x['source']=='energy_'+g,'repeat or group')
            seen.add(s)
            b=unpack(uid,key,records[key]['sha'])
            i=items[s+'_I']
            check(int(x['I'])==i['hit'] and all(v==i[k]for k,v in row(b).items()),'reference')
            if arms is None:arms=set(names)
            check(len(names)==len(arms)==6 and set(b['trials'])==set(names)==arms,'menu')
            for arm in names:
                q=b['trials'][arm]
                equality(b,q,FAMILIES[family])
                vals.append(item(x,family,arm,row(q)))
    return vals


def main():
    src,ids=source()
    vals=[];counts=[]
    for family in FAMILIES:
        batch=inventory(family,src,ids)
        for k in sorted({v['arm'] for v in batch}):
            block=[v for v in batch if v['arm']==k]
            counts.append(group(block))
            print(k,*(counts[-1][c]for c in ('n','gain','loss','loss_union','gain_T_no_late','new_unsafe')))
        vals.extend(batch)
    winners=[v for v in vals if v['gain_no_late']]
    seen={r['seed']for r in winners}
    check(seen=={x['seed']for x in src.values() if int(x['other_diagnostic_success'])},'additional witnesses')
    files={'pairs.csv':vals,'summary.csv':counts,'additional.csv':winners}
    for k,data in files.items():table(DEST/k,data)
    save(DEST/'receipt.json',dict(inputs=ids,fit_only=True,distinct=len({r['seed']for r in vals}),
          rows=len(vals),additional=len(seen),files={k:sha((DEST/k).read_bytes())for k in files},
          code=sha(Path(__file__).read_bytes())))


if __name__=='__main__':main()
