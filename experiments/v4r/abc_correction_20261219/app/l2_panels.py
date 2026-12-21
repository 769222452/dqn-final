"""Bind the exact L2 panels plus separately drawn, never repeated admission tasks."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import csv
from target_rl.scenario import scenario
from . import balanced, cohorts, paired_evidence
from .contract import check, file_sha256, content_hash, read, CFG, P, teacher_model

I=cohorts.I
NAME='V4R-L2-crossed-pair-17-v1'
SEAL='944216d5ef7e4b970ab17b1de3c8978a14ad2400e164d1fe1f150a8ed94e1943'
GATES='8ec50feddd5442d11e537110908bcdccc68f7264626eca120464b926d3cb20d5'
TASKS='d5efeddb408b1d3a22a02d32174e82ac3c82bb19a37dc385866303a477ff93a8'
FRACTIONS=('core','edge','explore')

def load_data():
    check(file_sha256(I/'l2_SEAL.json')==SEAL and file_sha256(I/'l2_tasks.csv')==TASKS
          and file_sha256(I/'l2_gates.json')==GATES,'L2 seal changed')
    lock=read(I/'l2_SEAL.json')
    check(content_hash(read(I/'l2_protocol.json'))==lock['protocol'],'selection protocol drift')
    layers={}
    with (I/'l2_tasks.csv').open(encoding='utf-8-sig',newline='') as src:
        for row in csv.DictReader(src):
            layers[row['case_id']]=row['band']
    ref={}
    seen=set()
    occupied=set()
    for role,n in [('fit',600),('holdout',200),('development',800)]:
        rows=read(I/('l2_'+role+'.json'))
        check(len(rows)==n and file_sha256(I/('l2_'+role+'.json'))==lock['panels'][role],
              'wrong frozen manifest '+role)
        paired_evidence.validate_manifest(rows,['fixed','morph'])
        count=Counter(layers[z['case_id']] for z in rows)
        check(count==dict(zip(FRACTIONS,[n*6//10,n*3//10,n//10])),'strata')
        xy=Counter()
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            seed=a['scenario']['seed']
            check(seed not in seen and a['scenario']==b['scenario']==asdict(scenario('L2',seed,CFG)),'L2 reference')
            seen.add(seed)
            for r in (a,b):
                D,V=r['target']['range_km'],r['target']['speed_mps']
                occupied.add(((D-1500)//10,(V-1050)//50))
                xy[D,V]+=1
        check(len(xy)*4==n and set(xy.values())=={4},'target replication')
        ref[role]=rows
    check(len(seen)==800 and len(layers)==1600,'panel denominator')
    raw=read(I/'l2_gates.json')
    check(raw['design']==lock['targets'] and raw['rng']==2026122108 and len(raw['gate'])==29,'gates')
    blocked={int(key.rsplit('_',2)[1]) for key in teacher_model()['fit_cases']}
    for start,end in [*CFG['v4r']['splits'].values(),P['test_scenario_range']]:
        blocked.update(range(start,end+1))
    check(not blocked&seen, 'teacher or reserved tasks overlap')
    gates=[]
    points=set()
    for i,plan in enumerate(raw['gate']):
        role=f'gate{i+2:02d}'
        rows=[]
        cnt=Counter()
        for j,(sid,a,b) in enumerate(plan):
            check(sid==44700000+i*400+j and sid not in seen and sid not in blocked,'gate seed')
            seen.add(sid)
            sc=asdict(scenario('L2',sid,CFG))
            for slot,(band,D,V) in enumerate([a,b]):
                cnt[slot,band]+=1
                check((D,V) not in points and 1500<=D<=2700 and 1057.744<=V<=1850
                      and ((D-1500)//10,(V-1050)//50) not in occupied,'reused gate target block')
                points.add((D,V))
                key=f'l2d17_{role}_{sid}_{slot}'
                rows.append(dict(case_id=key,scenario_id=f'L2_{sid}',target_id=key,scenario=sc,
                         target=dict(name=key,range_km=D,speed_mps=V),split=role,stream=17,slot=slot))
        check(len(rows)==800 and cnt=={(k,b):m for k in (0,1)
              for b,m in zip(FRACTIONS,[240,120,40])},'gate quota')
        paired_evidence.validate_manifest(rows,['fixed','morph'])
        gates.append(rows)
    return ref['fit'],ref['holdout'],ref['development'],gates,layers


def assemble(smoke=False):
    if smoke:
        # Reuse isolated smoke inputs only. Synthetic band markers exercise report plumbing.
        d=balanced.assemble(True)
        fit,hold=d['train'][0][:6],d['train'][0][6:]
        dev,gates=d['dev'],d['gate']
        layers={c["case_id"]:FRACTIONS[j%3] for j,c in enumerate(fit+hold+dev)}
    else:
        fit,hold,dev,gates,layers=load_data()
    train=fit+hold
    held=sorted({z['case_id'][:-2] for z in hold})
    plan=dict(source=balanced.SOURCE,profile='smoke' if smoke else 'full',seed=17,roles=['fixed','morph'],
              initialization='random',reference_use='none',collect='last_fitted_student',
              admit='fresh_matched_parent_vs_candidate',fitted_cases=len(fit),held_scenes=len(held),
              development='smoke' if smoke else 'sealed_L2_40_crossed_groups',formal_test=False,
              seal=SEAL,gates=GATES,bands_sha256=content_hash(layers),training_policy='uniform',
              probe='original_six_outputs_both_arms',protocol='separate_admission_no_dev_reuse')
    manifest=dict(name=NAME,variant=balanced.VARIANT,fit_seed=17,rounds=len(gates)+1,
                  test_access=False,binding=cohorts.input_identity(),holdout_sha256=content_hash(held),
                  train=[cohorts.entry("initial",train)],dev=cohorts.entry('development',dev),
                  gate=[cohorts.entry('admission',g) for g in gates],fit_sha256=content_hash(fit),
                  reserved_sha256=content_hash(hold),plan=plan)
    return dict(manifest=manifest,train=[train],holdout=held,dev=dev,gate=gates,bands=layers)

def validate(d):
    check(d==assemble(d["manifest"]["plan"]["profile"]=="smoke"),"wrong L2 split or pairing")
    return d
