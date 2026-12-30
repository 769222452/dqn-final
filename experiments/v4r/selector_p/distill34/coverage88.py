"""Descriptive, post hoc attribution of observed effects. No changes to a controller."""
from history83 import *
from collections import Counter
import stats80
TARGET=ROOT/'paired'/'attribution'

def early():
    proof=read(ROOT/'paired/bridge/verdict.json')
    check(not proof['eligible']and not (ROOT/'check.json').exists(),'stage disposition')
    _,mb,b=load76('bridge');z,md,d=load76('dev');r,mr,e=load76('refine')
    check(proof['dev']==md['records']and proof['bridge']==mb['records'],'receipt drift')
    check(read(ROOT/'decision85/decision_refine.json')['records']==mr['records'],'supplementary receipt')
    compare_to=actor83(recipe('first'))
    full=actor83(recipe())
    check(len(d)==544 and len(e)==816 and set(b)<set(d) and not set(e)&set(d),'scope')
    table0=[];counts=[]
    for phase,db in [('dev_recheck',d),('refine',e)]:
        timing=readt(ROOT/'paired'/('dev' if db is d else 'refine')/'timing.csv')
        lookup={q['seed']:q for q in timing}
        check(len(lookup)==len(timing)==len(db),'time link')
        for s,m in sorted(db.items()):
            base=m['F']
            check(m['J']['hit']==base['hit'],'middle changed success')
            w=lookup[s]
            if db is d:
                k=m['K']
                if s in b:
                    v=b[s]['L'];tag=audit_obs(v,full)
                    check(tag.endswith('_down')and not w['trigger'],'opposite direction only')
                else:
                    v=k;tag=w['trigger']
            else:
                v=m['L'];tag=w['tag']
                k=base if tag.endswith('_down')else v
                check(k['sequence']==w['release_proof'],'release audit')
            first=tag.startswith('p3_')
            h=v if first else base
            if db is d and ((tag and not first) or s in b):
                check(audit_obs(h,compare_to)==(tag if first else ''),'time mask')
            if db is e:check(h['sequence']==w['timing_proof'],'timing linkage')
            if tag.endswith('_down'):check(k['sequence']==base['sequence'],'K equivalence')
            check(k['hit']==base['hit'],'K attribution')
            entry=dict(stage=phase,seed=s,tile=v['tile'],event=tag,
                  action='none' if not tag else 'down' if tag.endswith('_down')else 'release',
                  recorded='real_L'if v['method']=='L' else 'matched_K',
                  J_hit=m['J']['hit'],F_hit=base['hit'],K_hit=k['hit'],L_hit=v['hit'],only_144_hit=h['hit'],
                  F_G=base['G'],L_G=v['G'],only_144_G=h['G'],D_before=base['d'],D_after=v['d'],V_before=base['v'],V_after=v['v'],
                  before_q=base['q_peak_kpa'],after_q=v['q_peak_kpa'],F_sha=base['sequence'],L_sha=v['sequence'],restricted_sha=h['sequence'])
            check((v['actions']!=base['actions'])==bool(tag),'trigger effect')
            table0.append(entry)
    for phase in ('dev_recheck','refine','descriptive_only'):
        pool=[q for q in table0 if phase=='descriptive_only'or q['stage']==phase]
        for action in ('release','down','none','total'):
            u=[q for q in pool if action=='total' or q['action']==action]
            pos=[q for q in u if q['F_hit']]
            neg=[q for q in u if not q['F_hit']]
            counts.append(dict(stage=phase,action=action,n=len(u),original_hit=len(pos),original_fail=len(neg),
                  lost=sum(1-q['L_hit']for q in pos),rescued=sum(q['L_hit']for q in neg),
                  success_L=sum(q['L_hit']for q in u),success_144=sum(q['only_144_hit']for q in u),
                  beyond_144=sum(bool(x['event'])and not x['event'].startswith('p3_')for x in u),
                  return_better=sum(q['L_G']>q['F_G']for q in u),return_worse=sum(q['L_G']<q['F_G']for q in u),
                  max_peak_q=max(q['after_q']for q in u)))
    table(TARGET/'by_direction.csv',counts)
    table(TARGET/'tasks.csv',table0)
    print('Triggered outcomes pooled for description only')
    for a in counts[-4:]:
        print(a['action'],*[a[x]for x in ['n','original_hit','original_fail','lost','rescued','success_L','success_144','beyond_144','return_better','return_worse']])
    save(TARGET/'disposition.json',dict(retained='J',frozen=pulse76.FROZEN,production_replaced=False,
       reason='L lost old hits. K did not improve fresh counts. Confirmatory cases have no outcomes.',
       check_started=False,verdict=digest(proof),computed=digest(table0),breakdown=digest(counts)))
if __name__=='__main__':early()
