"""Bounded, on-policy retests of successful training interventions.

Retain task identifiers and proposal coordinates, never old observations, labels
or rewards. Reconstruct this queue from verified rounds, even across rollbacks.
"""
from collections import Counter
from . import return_rollout as roll
from .contract import c, check, digest, np, pc

LIMIT = 4
SPEC = dict(schema='adaptive17/rescue-retest/1', limit=LIMIT, cap_includes_retests=True,
            source='completed safe rescue on fresh fit only; no labels in memory',
            order='least recently tried, oldest discovery, both miss first within round, digest',
            action='cycle complete successes; replace active q,w only in current feasible box',
            reserve='free first, then at most one fresh alternative per nonlate both-miss '
                    'reference with >=3 alternatives, keep minority groups and late slots intact',
            feedback='new collector, current state and terminal returns; no imputation')


def discoveries(r, selected, pairs):
    """Only called on the output of the verified, fresh paired reduction."""
    out = []
    for slot,pair in zip(selected,pairs,strict=True):
        case,j = slot['case'],slot['index']
        check(case['case_id']==pair['case_id'] and case['split']=='fit' and
              pair['index']==j and pair['group']==slot['group'], 'wrong discovery binding')
        actions = [trial['action'] for trial,value in zip(slot['trials'],pair['trials'],strict=True)
                   if value['status']=='used' and value['rescued'] and value['advantage']>0
                   and not pair['reference']['hit'] and value['outcome']['hit']
                   and not value['outcome']['physical_violation']]
        if actions:
            out.append(dict(origin=r,case=case,index=j,group=slot['group'],actions=actions,
                            last=0,visits=0))
    return out


def schedule(bank, r, selected, jobs, cap):
    """Reserve both legs before results are known. Never borrow from admission."""
    queue = sorted(bank,key=lambda x:(x['last'],x['origin'],x['group']!='both_miss',
                                      digest(x['case'])))
    donors = []
    for i,s in enumerate(selected):
        keys = [k for k in range(len(s['trials'])) if f'{i:02d}_{k}' in jobs]
        if s['group']=='both_miss' and s['actual_period']!='late' and len(keys)>=3:
            rank = digest([r,s['case']['case_id'],'reserve'])
            donors.append((-len(keys),rank,i,keys[int(rank,16)%len(keys)]))
    free = cap-len(jobs)
    check(free>=0,'overspent before memory')
    n = min(LIMIT,len(queue),(free+len(donors))//2)
    for _,_,i,k in sorted(donors)[:max(0,2*n-free)]:
        del jobs[f'{i:02d}_{k}']
        selected[i]['trials'][k]['skipped']='reserved_for_retest'
    chosen = []
    for i,entry in enumerate(queue[:n]):
        case = entry['case']
        check(0<entry['origin']<r and case['split']=='fit' and case['stream']==c.SEED and
              entry['last']<r and case['scenario']['level']=='L2','foreign retest')
        pick = entry['visits'] % len(entry['actions'])
        chosen.append(dict(origin=entry['origin'],case=case,index=entry['index'],
                           proposal=entry['actions'][pick],visit=entry['visits']+1))
        jobs[f'm{i}_ref'] = (case,None)
    check(len(jobs)+n<=cap, 'return memory budget')
    return chosen


def advance(bank,r,chosen,added):
    entries = {v['case']['case_id']:v for v in bank}
    check(len(entries)==len(bank),'duplicate memory task')
    for entry in chosen:
        k=entry['case']['case_id']
        old=entries[k]
        check(old['case']==entry['case'] and old['last']<r and old['visits']+1==entry['visit']
              and old['origin']==entry['origin'] and old['index']==entry['index']
              and old['actions'][old['visits']%len(old['actions'])]==entry['proposal'],
              'changed retest queue')
        entries[k]=dict(old,last=r,visits=entry['visit'])
    for entry in added:
        k=entry['case']['case_id']
        check(entry['origin']==r and k not in entries, 'repeated discovery')
        entries[k]=entry
    return list(entries.values())


def project(entry, ref):
    j=entry['index']
    if j>=len(ref['decisions']):
        return dict(status='unreached')
    d=ref['decisions'][j]
    lo,hi=roll.bounds(d['prev'])
    proposal=roll._vector(entry['proposal'])
    phase=pc.phase(j*pc.CYCLE,pc.SPEC['phases'])
    axes=[phase,phase+3]
    base=roll._vector(d['action'])
    action=base.copy()
    action[axes]=np.clip(proposal,lo,hi)[axes]
    if np.max(abs(action-base))<=1e-12:
        return dict(status='unchanged')
    return dict(status='scheduled',intervention=dict(index=j,action=action.tolist()))


def evaluate(chosen, refs, trials, actor, compare):
    rows,examples=[],[]
    for i,(item,ref) in enumerate(zip(chosen,refs,strict=True)):
        case=item['case']
        u=project(item,ref)
        row=dict(item,**u,reference_hit=ref['data']['row']['hit'])
        if 'intervention' in u:
            value,ex=compare(ref,trials[f'm{i}'],case,actor,u['intervention'])
            row.update(value)
            if ex is not None:
                row['example_sha256']=digest(ex)
                examples.append(ex)
        rows.append(row)
    values=[x for x in rows if 'advantage' in x]
    heads=Counter('correction' if x['index'] else 'plan' for x in examples)
    summary=dict(references=len(rows),branches=len(values),trainable=len(examples),
                 eligible_by_head=dict(heads),positive=sum(x['advantage']>0 for x in values),
                 negative=sum(x['advantage']<0 for x in values),zero=sum(x['advantage']==0 for x in values),
                 rescued=sum(x['rescued'] for x in values),lost=sum(x['lost'] for x in values),
                 statuses=dict(Counter(x['status'] for x in rows)))
    return rows,examples,summary


def validate_sources(visits, batch, generation):
    """No historical reward is consulted, including when an intervention failed."""
    memory=batch['memory']
    check(digest(memory)==batch['summary']['memory']['sha256'], 'changed memory record')
    count=batch['summary']['trainable']
    pairs=batch['examples'][count:]
    rows=memory['rows']
    used=[row for row in rows if row['status']=='used']
    check(len(used)==len(pairs) and len({x['case']['case_id'] for x in rows})==len(rows),
          'retest inventory')
    for row in rows:
        case=row['case']
        p=visits.get(case['case_id'])
        check(p is not None and p['case']==case and p['split']==case['split']=='fit'
              and row['collector']==batch['actor']
              and p['curriculum_round']==row['origin']<batch['round']
              and p['generation']==generation-batch['round']+row['origin'],
              'retest outside historical fit')
    for row,ex in zip(used,pairs,strict=True):
        check(row['case']['case_id']==ex['case_id'] and row['index']==ex['index']
              and row['intervention']['action']==ex['action'] and 0<abs(ex['advantage'])<=5
              and row['advantage']==ex['advantage']==row['outcome']['G']-row['reference_G']
              and digest(ex)==row['example_sha256'],
              'retest training example drift')
