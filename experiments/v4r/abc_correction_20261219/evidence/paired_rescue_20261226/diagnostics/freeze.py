"""Lock r02 F and its parent before extending coverage. No refitting or model selection."""
from probe import *
from time import sleep

def fixed():
    roles=c.read(ROOT/'weights_2.json')['actors']
    frozen={k:roles[k] for k in ('K','F')}
    plan=c.read(ROOT/'paired_jobs.json')
    main=c.read(ROOT/'probe.json')
    covered={p['case']['case_id'] for k,p in plan.items() if k.startswith('r02_F_') and '_p' not in k}
    tasks={p['case']['case_id']:p['case'] for k,p in plan.items() if '_F_' in k and '_p' not in k}
    assert len(covered)==5 and len(tasks)==10
    add=[tasks[k] for k in sorted(tasks.keys()-covered)]
    old=c.read(ROOT/'panel.json')
    new=panel.diagnostic(grid.depths(),2,12,suite=13)
    assert not {p['case']['scenario_id'] for p in old}&{p['case']['scenario_id'] for p in new}
    assert all((frozen['F']==v['h']) for k,v in plan.items() if k.startswith('r02_F_'))
    assert all((frozen['K']==v['h']) for k,v in main.items() if k.startswith('r02_K_'))
    save(ROOT/'freeze_manifest.json',dict(models=frozen,case_inventory=sorted(tasks),new=new,
         rule='fixed 2 F vs K; second diagnostic suite only; no optimization or retuning',
         cross_round=add))
    jobs={f'fixed_F_x{i}':dict(case=case,h=frozen['F']) for i,case in enumerate(add)}
    for i,x in enumerate(new):
        for name,h in frozen.items():
            jobs[f'fixed_{name}_q{i:02d}']=dict(case=x['case'],h=h)
    return jobs

if __name__=='__main__':
    jobs=fixed()
    assert len(jobs)==29
    while not (ROOT/'second_rows.json').is_file() and len(list((ROOT/'raw').glob('r0?_G_p*.gz')))<18:
        sleep(4)
    init_worker()
    run('fixed',jobs,6)
