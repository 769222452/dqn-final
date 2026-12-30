"""Conditional prospective evaluation. No model search or parameter fitting."""
from decision85 import *
from copy import deepcopy
NOTE=D/'P86_REVIEW_ZH.md'
PROOF=ROOT/'paired'/'bridge'
FAIL=('loss','new_unsafe','new_q','new_rejected','new_early')

def repeated(a,b):
    cols=('seed','tile','task','method','time','G','d','v','hit','reason','violation','violations',
          'q_peak_kpa','truth_violating_steps','certificates','passed','plant','actions','sequence')
    check(all(a[k]==b[k] for k in cols),'rerun mismatch '+a['key'])
def as_arm(x,k):
    y=dict(x)
    y.update(key=x['seed']+'_'+k,method=k)
    return y

def confirm_bridge():
    spec,dev_meta,base=load76('dev');cfg=read(ROOT/'refine.json')['recipes']
    plan0,meta,news=load76('bridge',True)
    decision0=read(PLACE/'decision_refine.json')
    check(decision0['eligible']and plan0['gate']==digest(decision0),'not eligible')
    check(plan0['recipes']==cfg and cfg['L']==recipe(),'actor changed')
    check(stats80.machine('bridge')==stats80.machine('refine')==stats80.machine('dev'),'platform changed')
    check(plan0['tasks']==pending_development()and len(news)==24,'not complete')
    l=actor83(recipe())
    audited={};rows=[]
    for s,r in base.items():
        if s in news:
            for arm in ('J','F'):repeated(news[s][arm],r[arm])
            x=news[s]['L']
            check(audit_obs(x,l).endswith('_down'),'unanticipated direction')
            src='new_L'
        else:
            x=r['K']
            audit_obs(x,l)
            src='exact_K'
        stats80.validate_endpoint(x)
        audited[s]={'J':r['J'],'F':r['F'],'L':as_arm(x,'L')}
        rows.append(dict(seed=s,tile=x['tile'],source=src,J=r['J']['hit'],F=r['F']['hit'],L=x['hit'],
            J_return=r['J']['G'],L_return=x['G'],proof=x['sequence'],**compare(r['J'],x)))
    table(PROOF/'tasks.csv',rows)
    pairs=[]
    for a in ('J','F'):
        contrast=compare_join(audited,a,'L',False)['counts']
        pairs.append(dict(ref=a,**contrast))
        print(a,'L',[(n,contrast[n])for n in ('win',*FAIL,'mean_G')])
    ok=not any(q[k]for q in pairs for k in FAIL)
    result=dict(eligible=ok,gate=digest(decision0),dev=dev_meta['records'],bridge=meta['records'],
         comparisons=pairs,n=len(rows),rerun=len(news),posthoc=True,protocol=sha(NOTE.read_bytes()))
    save(PROOF/'verdict.json',result)
    return result

def register_check():
    v=confirm_bridge()
    check(v['eligible'],'old losses or new hazards')
    roles0=read(ROOT/'refine.json')['recipes']
    cohort=cohort77.split('check')
    check(len(cohort)==1632 and roles0['L']==recipe(),'clock or controller')
    register(plan('check',cohort,['J','I','T','L'],'One prospective panel, only one candidate. No refitting.',
        recipes={'L':roles0['L']},trace=['J','L'],eligibility=digest(v),design=sha(NOTE.read_bytes()),
        gate_spec=sha((D/'P83_RULE_ZH.md').read_bytes())))

def final_mask(analysis=False):
    spec,meta,out=load76('check')
    proof=read(PROOF/'verdict.json')
    check(proof['eligible'] and spec['eligibility']==digest(proof)and spec['design']==sha(NOTE.read_bytes()),'bridge not verified')
    check(spec['recipes']['L']==recipe()and spec['gate_spec']==sha((D/'P83_RULE_ZH.md').read_bytes()),'candidate drift')
    check(stats80.machine('check')==stats80.machine('refine'),'platform')
    stats80.check_panel(spec,out,'check')
    f=roles({'F':read(BOX/'recipes.json')['F']})
    l=actor83(recipe())
    pulse=[];mask=[]
    for x in spec['tasks']:
        s=x['seed'];u=out[s]
        check(not audit_obs(u['J'],f['J']),'J early')
        tag=audit_obs(u['L'],l)
        if tag:pulse.append(x)
        else:check(not audit_obs(u['L'],f['F']),'cannot reuse full F')
        mask.append(dict(seed=s,tile=x['tile'],tag=tag,sequence=u['L']['sequence'],J=u['J']['hit'],L=u['L']['hit']))
    table(ROOT/'paired/check'/'timing.csv',mask)
    print('Final trigger count',len(pulse),Counter(r['tag']for r in mask))
    if analysis:
        stats80.analyze('check','check',[('J','L'),('I','L'),('T','L'),('I','J'),('T','J')])
        if pulse:register(plan('timing',pulse,['J','F','L'],'Full ablation for each actually changed flight, locked protocol.',
             recipes=read(ROOT/'refine.json')['recipes'],trace=['F','L'],source=meta['records'],design=sha(NOTE.read_bytes())))
    return out,pulse,meta

def timing():
    panel,pulse,orig=final_mask()
    todo={}
    if pulse:
        spec,meta,todo=load76('timing',True)
        check(spec['tasks']==pulse and spec['source']==orig['records']and spec['design']==sha(NOTE.read_bytes()),'unexpected timing cases')
        check(stats80.machine('check')==stats80.machine('timing') and spec['recipes']==read(ROOT/'refine.json')['recipes'],'version')
        f=roles({'F':spec['recipes']['F']})['F']
    log=[]
    for s,u in panel.items():
        if s in todo:
            for m in ('J','L'):repeated(todo[s][m],u[m])
            a=todo[s]['F'];stats80.validate_endpoint(a)
            check(not audit_obs(a,f),'F intervention')
        else:a=u['L']
        u['F']=as_arm(a,'F')
        log.append(dict(seed=s,tile=a['tile'],source='rerun'if s in todo else 'verified_equal',
                   F_hit=a['hit'],L_hit=u['L']['hit'],F_G=a['G'],L_G=u['L']['G'],
                   F_sequence=a['sequence'],L_sequence=u['L']['sequence'],**compare(a,u['L'])))
    stats,pairs=stats80.build_stats(panel,['J','F','L'],[('F','L'),('J','F')])
    loc=ROOT/'paired/timing'
    table(loc/'contrasts.csv',pairs)
    table(loc/'all.csv',log)
    # Never interpret timing or throughput on reused records as a benchmark.
    for p in pairs:print(p['ref'],p['alt'],*[p[k]for k in ('win','loss','new_unsafe','paired_p','mean_G')])

if __name__=='__main__':
    cmd={'bridge':confirm_bridge,'register':register_check,'audit':lambda:final_mask(True),'timing':timing}
    cmd[sys.argv[1]]()
