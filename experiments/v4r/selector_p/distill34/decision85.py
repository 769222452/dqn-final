"""Enforce the registered, asymmetric development gates. No fitting here."""
from history83 import *
from collections import Counter
from math import fsum
import cohort77,refine83
from design76 import register,plan
PLACE=ROOT/'decision85'

def decision(pair, require_mean=True):
    n=pair['n']
    for k in ('win','loss','shared','both_failed','new_unsafe','new_q','new_rejected','new_early'):
        check(type(pair[k])is int and 0<=pair[k]<=n,'paired count')
    check(n>0 and n==sum(pair[t] for t in ('win','loss','shared','both_failed')),'paired denominator')
    check(math.isfinite(pair['mean_G']),'nonfinite gain')
    failed=[]
    if pair['win']<=pair['loss']:failed.append('no_increment')
    if require_mean and pair['mean_G']<=0.:failed.append('no_return_gain')
    failed.extend(x for x in ('loss','new_unsafe','new_q','new_early','new_rejected') if pair[x])
    return failed

def compare_join(db,a,b,require_mean):
    sa=[u[a]for s,u in sorted(db.items())];sb=[u[b]for s,u in sorted(db.items())]
    d=stats80.paired(sa,sb)
    d['mean_G']=fsum(v['G']-u['G']for u,v in zip(sa,sb))/len(sa)
    return dict(ref=a,alt=b,counts=d,fail=decision(d,require_mean))

def legacy():
    _,meta,flights=load76('verify')
    check(meta['records']==read(BOX/'seal.json')['records'],'history review')
    v=readt(ROOT/'forensics/eight.csv')
    check(len(v)==len({u['seed']for u in v})==8,'eight')
    tested=readt(AREA/'replay.csv')
    check(len(tested)==len({x['seed'] for x in tested})==111,'opposite direction')
    replay=read(AREA/'replay_seal.json')
    check(replay['code']==sha((D/'reserve83.py').read_bytes()) and replay['recipe']==recipe(),'intervention drift')
    check(not {u['seed']for u in v}&{x['seed']for x in tested},'eight decisions changed')
    rows=[]
    for x in v:
        s=x['seed'];u=flights[s];j,r=u['J'],u['K']
        check(x['T_hit']=='1' and not j['hit']and r['hit'],'legacy case')
        check(audit_obs(r,actor83(recipe()))==audit_obs(r,roles({'K':read(BOX/'recipes.json')['K']})['K']),'new effect')
        second=None
        if 'obs'in u['F'] and 'obs'in r:
            second=next((48*i for i,(f,k)in enumerate(zip(u['F']['obs'],r['obs']))if f[1]!=k[1]),None)
        rows.append(dict(seed=s,original_I=int(x['I_hit']),teacher=1,early_start=second,
             **{k+'_'+n:t[n]for k,t in u.items()if k in ('J','F','K')for n in
             ('hit','time','q_peak_kpa','reason','d','v','intervention')},proof=r['sequence']))
    table(PLACE/'eight_verified.csv',rows)
    check(sum(x['F_hit']for x in rows)==5 and sum(x['K_hit']for x in rows)==8,'breakdown')
    return dict(locked=meta['records'],cases=digest(rows),eight=len(rows),middle_late=sum(x['F_hit']for x in rows),
        added_early=sum(x['K_hit']-x['F_hit']for x in rows))

def dev():
    spec,meta,out=load76('dev')
    stats80.check_panel(spec,out,'dev')
    check(spec['dev_rules']==sha((D/'P81_DEV_ZH.md').read_bytes()),'dev preregistration')
    pairs=[compare_join(out,'J',t,True)for t in ('G','F','K')]
    result=dict(panel='dev',uid=meta['uid'],records=meta['records'],n=len(out),comparisons=pairs,
       eligible=[x['alt']for x in pairs if not x['fail']])
    check(not result['eligible'],'change in reported development result')
    save(PLACE/'decision_dev.json',result)
    print('dev',[(x['alt'],x['fail'])for x in pairs])
    return result

def pending_development():
    # Off-policy audit, never score an altered trajectory with an old reward.
    spec,m,out=load76('dev')
    rc=actor83(recipe())
    k=roles(spec['recipes'])['K']
    todo=[];mask=[]
    for x in spec['tasks']:
        s=x['seed'];r=out[s]['K']
        delta=deploy78.replay(r['obs'],rc,k)
        if delta['step']is not None:
            check(delta['new'].endswith('_down')and not audit_obs(r,k),'unexpected L change')
            todo.append(x)
        else:check(delta['marker']is None and audit_obs(r,rc)==audit_obs(r,k),'inexact path')
        mask.append(dict(seed=s,first=delta['step'],new=delta['new'],old_sequence=r['sequence']))
    table(PLACE/'overlap_mask.csv',mask)
    print('Additional changed decisions only',len(todo),'of',len(out))
    return todo

def check_refine():
    d=dev()
    z,meta,out=load76('refine')
    check(z==refine83.intent(),'supplementary protocol drift')
    check(read(ROOT/'paired/refine/provenance.json')['records']==meta['records'],'summary missing')
    for s,t in out.items():
        check(set(t)=={'J','F','L'},'supplementary panel')
        for v in t.values():stats80.validate_endpoint(v)
    a=legacy()
    pairs=[compare_join(out,t,'L',t=='J')for t in ('J','F')]
    ok=not any(x['fail']for x in pairs)
    answer=dict(panel='refine',uid=meta['uid'],records=meta['records'],n=len(out),comparisons=pairs,
       historical=a,initial=digest(d),eligible=ok,action='independent_old_panel_audit'if ok else 'retain_J_keep_check_closed')
    print('refine',[(x['ref'],x['fail'])for x in pairs],answer['action'])
    save(PLACE/'decision_refine.json',answer)
    return answer

def precheck():
    decision0=check_refine()
    check(decision0['eligible'],'candidate not qualified')
    todo=pending_development()
    check(bool(todo),'redundant run, needs no replay')
    spec=read(ROOT/'refine.json')
    register(plan('bridge',todo,['J','F','L'],'K vs L changed cases on old dev, exclude from independent validation',
                  recipes=spec['recipes'],trace=['L'],gate=digest(decision0),source=spec['rules']))

if __name__=='__main__':
    args={'dev':dev,'old':legacy,'mask':pending_development,'refine':check_refine,'bridge':precheck}
    args[sys.argv[1]]()
