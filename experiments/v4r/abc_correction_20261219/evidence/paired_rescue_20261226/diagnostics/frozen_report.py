"""One immutable model for all historical cases. All baseline references are reported."""
from summarize import *
from collections import defaultdict
def main():
    init_worker()
    x=verify('fixed')
    a=c.read(ROOT/'fixed.json')
    seal=c.read(ROOT/'freeze_manifest.json')
    ids=seal['models']
    h=ids['F']
    archive=c.read(ROOT/'extra0_rows.json')
    cases=defaultdict(list)
    for r in (2,3,17):
        for i,p in reference(r).items():
            cases[p['case']['case_id']].append((r,p,i))
    assert sorted(cases)==seal['case_inventory']
    results=[]
    def construct(case,y):
        assert y['case_id']==case['case_id'] and y['controller']['policy_sha256']==h
        return {k:y[k] for k in b.OUTCOME_FIELDS}
    for key in sorted(cases):
        items=cases[key]
        case=items[0][1]['case']
        assert all(case==p['case'] for r,p,i in items)
        if items[0][0]==2:
            code='r02_F_'+items[0][2]
            y=archive[code]['row']
        else:
            code,=[k for k,v in a.items() if k.startswith('fixed_F_x') and v['case']==case]
            y=x[code]['row']
        before=[p['reference']['hit'] for _,p,_ in items]
        results.append(dict(case_id=key,rounds='/'.join(str(r) for r,_,_ in items),
                            collector_hit='/'.join(str(int(v)) for v in before),ever_hit=any(before),
                            always_hit=all(before),source=code,**construct(case,y)))
    record('single_policy',results)
    new=seal['new']
    assert new==panel.diagnostic(grid.depths(),2,12,suite=13)
    arms={arm:[x[f'fixed_{arm}_q{i:02d}']['row'] for i in range(12)] for arm in ids}
    checks=panel.assess(new,arms['K'],arms['F'])
    for arm in ids:
        assert all(v['controller']['policy_sha256']==ids[arm] for v in arms[arm])
    record('second_panel',[dict(case_id=y['case_id'],seed=y['seed'],arm=k,range_km=y['target_range_km'],
                            speed_mps=y['target_speed_mps'],**{f:y[f] for f in b.OUTCOME_FIELDS})
                            for k,rows in arms.items() for y in rows])
    info=dict(n=len(results),new_flights=len(x),models=ids,retained=sum(x['hit'] and x['ever_hit'] for x in results),
              previously_hit=sum(x['ever_hit'] for x in results),hits=sum(x['hit'] for x in results),
              lost_ids=[x['case_id'] for x in results if x['ever_hit'] and not x['hit']],
              new_hits=[x['case_id'] for x in results if not x['ever_hit'] and x['hit']],second=checks)
    print(info)
    save(DEST/'frozen.json',info)
if __name__=='__main__':main()
