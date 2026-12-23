"""A path per target/field. This is a hindsight existence certificate only."""
from .metrics import *
from .extra import EX,K,EXTRA
from itertools import combinations
def evidence():
    p=load(cloud.OUT/'policies/final.json')
    b=load(ROOT/'receipts/dev.json')['records']['base']
    data=rows('diagnostic')
    missing={row['seed']for row in b if not row['hit']}
    families={m:{r['k']for r in data if r['role']==m and r['hit']} for m in diagnostic()}
    cover=set().union(*families.values())
    check(len(missing)==19 and missing-cover=={K} and len(data)==741,'coverage')
    # Smallest set cover over 39 diagnostic arms only. A subset is NOT evaluated on all 120.
    for n in range(1,20):
        chosen=next((g for g in combinations(families,n) if set().union(*(families[m]for m in g))==cover),None)
        if chosen:break
    print('cover',chosen,[len(families[q])for q in chosen])
    selected=[]
    for k in ids('dev'):
        if k not in missing:role='base'
        elif k==K:role='x01'
        else:role=next(m for m in chosen if k in families[m])
        rel='extension/x01.json.gz' if k==K else f'flights/{role}/{k}.json.gz'
        f=ROOT/rel;z=load(f);d=z['data']
        check(z['case']==CASES[k] and z['backbone']==PARENT and z['digest']==digest(d),'case identity')
        rule=EXTRA[role]if k==K else load(ROOT/'policies'/f'{role}.json')['rule']
        r=validate(d,p,rule,k)
        check(len(d['steps'])==400 and r['hit']and r['t_end']==1200 and not r['failed']and not r['physical_violation']
              and r['min_margin']>=-1e-7 and all(x['committed']for x in d['execution']),'missing certified path')
        selected.append(dict(seed=k,case_id=CASES[k]['case_id'],case_hash=digest(z['case']),role=role,
            host='Windows' if k==K else 'Linux',targetD=r['target_range_km'],targetV=r['target_speed_mps'],
            distance=r['range_km'],speed=r['V_end'],dD=r['dD_km'],dV=r['dV_mps'],margin=r['min_margin'],
            switches=r['n_switches'],source='output/'+rel,sha256=file_sha256(f)))
    table('逐任务命中轨迹.csv',selected)
    save(R/'存在性证据.json',dict(selected=selected,diagnostic_cover=list(chosen),unified_score=False))
    print('witnesses',len(selected),Counter(r['role'] for r in selected),'min',min(x['margin']for x in selected),
          'max abs',max(abs(x['dD'])for x in selected),max(abs(x['dV'])for x in selected))
    for m in chosen:print(m,diagnostic()[m],labels(families[m]))
    return selected
if __name__=='__main__':evidence()
