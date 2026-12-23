"""Describe where changes actually reach the actuator. No new selection, training or flight."""
from .evaluate import *

def entry(x):
    return None if x is None else ('048-399' if x<400 else ('400-799' if x<800 else '800-1199'))

def effects(rows):
    bins={}
    for col in ('request','execution','geometry'):
        vals=[r['first_'+col+'_change_s'] for r in rows]
        bins[col]=dict(Counter((entry(v) or 'unchanged') for v in vals))
    return dict(n=len(rows),gained=sum(r['delta_hit']==1 for r in rows),lost=sum(r['delta_hit']==-1 for r in rows),
                improved=sum(r['delta_G']>0 for r in rows),worse=sum(r['delta_G']<0 for r in rows),
                identical_path=sum(r['same_path']for r in rows),mean_delta_G=float(np.mean([r['delta_G']for r in rows])),
                first_divergence=bins)

def analyze():
    release=load(OUT/'release.json')
    check(release['protocol']==digest(eval_design()),'wrong eval')
    frozen=load(OUT/'frozen.json')
    check(frozen['policy']==get_model('final')['sha256']==release['policy'],'model drift')
    panels={}
    for s in SPLITS:
        rep=load(OUT/(s+'_report.json'))
        check(digest(rep)==release['results'][s] and rep['table']==file_sha256(OUT/(s+'_pairs.csv')),'report id')
        # JSON drives all arithmetic. Never parse a spreadsheet boolean as a Python string truth value.
        rows=[table(s,k,get_data('v15',k,parent()),get_data('final',k,get_model('final')),set(frozen['fit_used'])) for k in ids(s)]
        groups={}
        for r in rows:
            group='hit' if r['v15_hit'] else ('miss_short_gt10' if not r['v15_failed'] and r['v15_dD_km']< -10 else 'other_miss')
            groups.setdefault(group,[]).append(r)
        transitions=Counter((r['v15_reason'],r['final_reason']) for r in rows)
        changed=[r for r in rows if r['delta_hit']]
        check(len(changed)==rep['pair']['gained']+rep['pair']['lost'],'gross transitions')
        panels[s]=dict(overall=effects(rows),groups={g:effects(v)for g,v in groups.items()},
                       transitions=[dict(before=a,after=b,n=n)for (a,b),n in sorted(transitions.items())],
                       changed_hits=changed)
    rounds=[]
    for i in range(1,5):
        file=OUT/f'round{i:02}.json'
        check(frozen['trials'][i-1]==file_sha256(file),'training manifest')
        r=load(file)
        v=r['base'];u=r['updated'];s=r['scores']
        gains=[q['weighted_G']-v['weighted_G'] for q in s.values()]
        vals=[q['case_G']for q in s.values()]
        rounds.append(dict(i=i,hits_v15=v['hits'],hits_update=u['hits'],
                           weighted_delta=u['weighted_G']-v['weighted_G'],weighted_v15=v['weighted_G'],
                           weighted_update=u['weighted_G'],probes_G_up=sum(g>0 for g in gains),
                           probes_G_down=sum(g<0 for g in gains),probes_G_equal=sum(g==0 for g in gains),
                           probe_failures=sum(q['failed']for q in s.values()),update_failures=u['failed'],
                           physical=sum(q['physical']for q in s.values())+u['physical'],
                           probe_min=min(gains),probe_max=max(gains),
                           n_changed=sum(len(set(x))>1 for x in zip(v['case_G'],*vals))))
    durations={}
    for f in sorted((OUT/'flights').glob('*/*.json.gz')):
        role=f.parent.name
        r=load(f)['data']['row']
        durations.setdefault(role if not role.startswith(('g','update')) else 'search',[]).append(r)
    expected={'search':432,'v15':280,'zero':6,'final':280,'reload':3}
    check({k:len(v)for k,v in durations.items()}==expected,'wrong flight counts')
    total=sum(sum(r['wall_s']for r in values)for values in durations.values())
    data=dict(evaluation=digest(release),panels=panels,rounds=rounds,worker_hours=total/3600,
              cost={k:c.summary(v)for k,v in durations.items()},
              actual_launches=sum(expected.values()),n_optimization_scenarios=48,
              formula='first differing certified CL, source, target or commit; 3 s resolution')
    save(OUT/'diagnostics.json',data)
    print('VERIFIED',data['actual_launches'],'episodes,',round(data['worker_hours'],2),'worker-hours')
    return data

if __name__=='__main__':analyze()
