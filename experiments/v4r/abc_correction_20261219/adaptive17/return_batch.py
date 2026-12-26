"""Fit-only, bounded Monte Carlo policy improvement for the coverage curriculum.

The labelled student visits determine the jobs *before* observing any alternative
return. The independent NET replay is the paired reference, never the teacher.
"""
from collections import Counter
import os
from concurrent.futures import as_completed
from functools import lru_cache
import gzip
import json
import traceback

from . import coverage_design as grid, flights, return_rollout as roll
from .contract import ROOT, c, check, digest, file_sha256, np, pc, save
OPEN = os.environ.get("ADAPTIVE17_OPEN") == "1"
if OPEN:
    from . import open_design as grid
    from . import return_memory as memory

CASES, ATTEMPTS = 16, 4
MAX_FRESH = CASES * (1 + ATTEMPTS)
MAX_EXTRA = MAX_FRESH + (2 * memory.LIMIT if OPEN else 0)
SPEC = dict(schema='adaptive17/return-batch/1', selection_seed=172403,
            quotas=dict(both_miss=12, teacher_only=2, student_hit=2),
            fill=['both_miss', 'teacher_only', 'student_hit'],
            balance='fewest already selected in region then seeded SHA256 rank',
            cycle='alternate initial and uniform hash of reached later cycles, fallback initial',
            proposals='active phase q,w; axial and joint sign sets alternate',
            q_step=.06, w_step=.2, attempts=ATTEMPTS, max_flights=MAX_EXTRA,
            reference='NET replay of current labelled fit visit, same frozen collector',
            continuation='replace exactly one retained plan, close the loop with the collector',
            reward='original terminal G difference, no shaping or imputation',
            training='different requests and nonzero advantage with a completed safe winner',
            reuse='current collector and round only; archive older policy-dependent comparisons')
if OPEN:
    SPEC.update(schema='adaptive17/return-batch/open/3', max_fresh=MAX_FRESH,
                periods=dict(initial=[0,0],early=[1,3],middle=[4,12],late=[13,24]),
                period_quotas=dict(initial=8,early=4,middle=2,late=2),
                rotation=dict(teacher_only=['early','middle','early','late'],
                              student_hit=['early','late','early','middle']),
                teacher_correction_joint=[False,True,True,False],
                proposals='half axial and half joint per period, opposite moves for the two '
                          'minority groups and their initial slots, invert moves every four rounds',
                cycle='48 s, uniform hash within reached indices of the assigned period',
                slot_order='latest first, independent SHA256 of [case rank, "slot"] within group',
                assignment='honor available group quotas, maximize period matches, corrections, '
                           'planned late both_miss matches, then group matches, in that order. '
                           'Reserve latest clocks first and fall back to latest reached period')


def _open_slots(r):
    """Cross group, clock and proposal family before consulting any fit outcomes."""
    phase = (r-1)%4
    invert = bool((r-1)//4%2)
    teacher_joint = SPEC['teacher_correction_joint'][phase] ^ invert
    minority = {}
    for group,joint in [('teacher_only',teacher_joint),('student_hit',not teacher_joint)]:
        minority['initial',not joint] = group
        minority[SPEC['rotation'][group][phase],joint] = group
    slots = []
    for period,quota in SPEC['period_quotas'].items():
        for i in range(quota):
            joint = bool(i%2) ^ invert
            group = minority.get((period,joint),'both_miss') if i<2 else 'both_miss'
            slots.append((period,group,joint))
    # In a tie, reserve the double-miss slot before a possible group swap.
    return sorted(slots,key=lambda x:(-SPEC['periods'][x[0]][0],x[1]!='both_miss'))


def _assign(slots, capacity):
    """Match the 16 slots to groups. Reached periods form nested sets within each group."""
    groups = SPEC['fill']
    floor = [min(SPEC['quotas'][g],capacity['initial'][g]) for g in groups]

    @lru_cache(None)
    def best(i, totals, reserved):
        if i==len(slots):
            return 0,0,0,0,()
        period,planned,_ = slots[i]
        choices = []
        for j,g in enumerate(groups):
            if totals[j]>=capacity['initial'][g]:
                continue
            counts = list(totals)
            counts[j] += 1
            if sum(max(0,q-n) for q,n in zip(floor,counts))>len(slots)-i-1:
                continue
            # Later reservations also consume every earlier capacity. Defer
            # misses so a fallback cannot displace another exact reservation.
            matched = list(reserved)
            reached = matched[j]<capacity[period][g]
            matched[j] += int(reached)
            misses,initial,late,swaps,path = best(i+1,tuple(counts),tuple(matched))
            # Before the initial slots, totals count all correction requests,
            # including deferred ones. Only the excess must lose that head.
            loses_head = period!='initial' and totals[j]>=capacity['early'][g]
            loses_late = period=='late' and planned=='both_miss' and (g!=planned or not reached)
            # Resolve remaining ties by preserving a later slot, then fill order.
            choices.append((misses+int(not reached),initial+int(loses_head),late+int(loses_late),
                            swaps+int(g!=planned),((not reached,j),)+path))
        return min(choices)

    empty = (0,)*len(groups)
    *_,path = best(0,empty,empty)
    return [(groups[j],not deferred) for deferred,j in path]


def _select_open(pending, rank, r):
    periods = SPEC['periods']
    capacity = {p:Counter() for p in periods}
    lengths = {}
    for k,(item,group) in pending.items():
        n = len(item['student']['plans'])
        check(0<n<=25 and n==len(item['student']['labels']), 'invalid student plan count')
        lengths[k] = n
        for p,(lo,_) in periods.items():
            if n>lo:
                capacity[p][group] += 1
    slots = _open_slots(r)
    assigned = _assign(slots,capacity)
    taken = Counter()
    by_group = {g:[] for g in SPEC['fill']}
    # Reserve exact corrections first, deferred corrections next, and initial visits last.
    for i in sorted(range(len(slots)),key=lambda i:(slots[i][0]=='initial',not assigned[i][1])):
        planned,expected,_ = slots[i]
        group,reached = assigned[i]
        reasons = []
        if group!=expected:
            scarce = capacity['initial'][expected]<SPEC['quotas'][expected]
            reasons.append('group_shortfall' if scarce else 'reach_swap')
        actual = planned
        if not reached:
            actual = next(p for p in reversed(periods) if capacity[p][group]>taken[group])
            reasons.append('period_unreached')
        by_group[group].append((i,actual,reasons))
        taken[group] += 1

    # Keep the original group order, including top-ups, and regional ranks.
    # A visit can take the latest slot it reaches without ever depriving a
    # tighter slot of a candidate. Only skip a visit that reaches no slot.
    order,topups,required = [],[],{}
    for group,requests in by_group.items():
        requests.sort(key=lambda x:periods[x[1]][0],reverse=True)
        required[group] = [periods[p][0] for _,p,_ in requests]
        quota = min(len(requests),SPEC['quotas'][group])
        order.extend([group]*quota)
        topups.extend([group]*(len(requests)-quota))
    counts = Counter()
    chosen = {}
    for group in order+topups:
        needs = required[group]
        keys = (k for k,(_,g) in pending.items() if g==group and lengths[k]>needs[-1])
        k = min(keys,key=lambda k:(counts[pending[k][0]['cell']],rank[k]))
        chosen[k] = pending.pop(k)
        counts[chosen[k][0]['cell']] += 1
        needs.remove(next(lo for lo in needs if lengths[k]>lo))

    # Decouple the regional selection order from clocks and proposal families.
    selected = {}
    for group,requests in by_group.items():
        keys = sorted((k for k,(_,g) in chosen.items() if g==group),
                      key=lambda k:digest([rank[k],'slot']))
        for i,actual,reasons in requests:
            planned,expected,joint = slots[i]
            lo,hi = periods[actual]
            k = next(k for k in keys if lengths[k]>lo)
            keys.remove(k)
            item = chosen[k][0]
            hi = min(hi,lengths[k]-1)
            j = lo+int(digest([rank[k],'cycle']),16)%(hi-lo+1)
            selected[k] = dict(case=item['case'],cell=item['cell'],tile=item['tile'],
                               group=group,index=j,joint=joint,planned_group=expected,
                               planned_period=planned,actual_period=actual,fallback_reasons=reasons,
                               teacher_hit=item['teacher']['row']['hit'],
                               student_hit=item['student']['row']['hit'])
    check(len(selected)==CASES,'insufficient distinct fit cases')
    return [selected[k] for k in chosen]


def _group(t, s):
    return 'student_hit' if s else 'teacher_only' if t else 'both_miss'


def select(fit, actor, r):
    """No history, hold, admission, or panel outcomes enter the sample."""
    check(len(fit)==grid.FIT and 1<=r<=grid.ROUNDS, 'return selection inventory')
    counts = Counter()
    pending = {}
    rank = {}
    for p in fit:
        case = p['case']
        k = case['case_id']
        t, s = p['teacher']['row'], p['student']['row']
        seed = case['scenario']['seed']
        check(k not in pending and p['split']==case['split']=='fit'
              and p['generation']==grid.ORIGIN+r and p['curriculum_round']==r
              and case['scenario']['level']=='L2'
              and grid.OFFSET['fit']+2000*r<=seed<grid.OFFSET['fit']+2000*r+grid.FIT
              and k==t['case_id']==s['case_id']==f'cv17_fit_{seed}_0'
              and t['seed']==s['seed']==seed
              and (grid.valid_fit(p) if OPEN else grid.TILES[p['tile']]['cell']==p['cell'])
              and s['controller']['policy_sha256']==actor
              and t['controller'].get('policy_sha256') is None
              and type(t['hit']) is type(s['hit']) is bool, 'foreign fit task/collector')
        rank[k] = digest([SPEC['selection_seed'], r, k])
        pending[k] = (p, _group(t['hit'], s['hit']))
    if OPEN:
        return _select_open(pending,rank,r)
    selected = []
    def take(group, limit):
        for _ in range(limit):
            keys = [k for k, (_, g) in pending.items() if g==group]
            if not keys:
                break
            k = min(keys, key=lambda a:(counts[pending[a][0]['cell']], rank[a]))
            p = pending.pop(k)[0]
            counts[p['cell']] += 1
            n = len(p['student']['plans'])
            check(0<n<=25 and n==len(p['student']['labels']), 'invalid student plan count')
            j = 0
            if n>1 and (len(selected)+r)%2==0:
                j = 1 + int(digest([rank[k],'cycle']),16) % (n-1)
            # Each head sees both joint and single-coordinate trials.
            joint = (len(selected)//2+r)%2==0
            selected.append(dict(case=p['case'], cell=p['cell'], tile=p['tile'],
                                 group=group, index=j, joint=joint,
                                 teacher_hit=p['teacher']['row']['hit'],
                                 student_hit=p['student']['row']['hit']))
    for group in SPEC['fill']:
        take(group,SPEC['quotas'][group])
    for group in SPEC['fill']:
        take(group,CASES-len(selected))
    check(len(selected)==CASES, 'insufficient distinct fit cases')
    return selected


def proposals(index, prev, base, joint):
    """Action = absolute retained plan. The later head can move at most DELTA."""
    lo, hi = roll.bounds(prev)
    u = np.asarray(base, float)
    check(type(index) is int and 0<=index<25 and (prev is None)==(index==0)
          and u.shape==(6,) and np.all(u>=lo-1e-12) and np.all(u<=hi+1e-12),
          'invalid action context')
    phase = pc.phase(index*pc.CYCLE,pc.SPEC['phases'])
    signs = ((1,1),(1,-1),(-1,1),(-1,-1)) if joint else ((1,0),(-1,0),(0,1),(0,-1))
    seen = {tuple(u):'unchanged'}
    for q, w in signs:
        raw = u.copy()
        raw[phase] += q*SPEC['q_step']
        raw[phase+3] += w*SPEC['w_step']
        v = np.clip(raw,lo,hi)
        skip = next((why for value,why in seen.items()
                     if np.max(np.abs(v-value))<=1e-12),None)
        seen.setdefault(tuple(v),'duplicate')
        yield dict(raw=raw.tolist(), action=v.tolist(), skipped=skip)


def design(fit, actor, r):
    inventory = {p['case']['case_id']:p for p in fit}
    selected = select(fit,actor,r)
    jobs = {}
    for i, row in enumerate(selected):
        case, j = row['case'], row['index']
        student = inventory[case['case_id']]['student']
        plans = student['plans']
        prev = plans[j-1][1] if j else None
        row['trials'] = list(proposals(j,prev,plans[j][1],row['joint']))
        jobs[f'{i:02d}_ref'] = (case,None)
        for a,trial in enumerate(row['trials']):
            if trial['skipped'] is None:
                jobs[f'{i:02d}_{a}'] = (case,dict(index=j,action=trial['action']))
    check(CASES<=len(jobs)<=MAX_FRESH, 'fresh return budget')
    return selected,jobs


def _worker(key, name, case, actor, intervention):
    try:
        record = roll.simulate(case,actor,intervention)
        obj = dict(key=key,name=name,record=record)
        return gzip.compress(c.encode(obj),compresslevel=2,mtime=0)
    except Exception as exc:
        err = dict(key=key,name=name,case=case,actor=actor,intervention=intervention,
                   traceback=traceback.format_exc())
        import time
        save(ROOT/'errors'/key/(name+'_'+str(time.time_ns())+'.json'),err)
        exc.add_note('return rollout '+key+' / '+name)
        raise


def _dispatch(folder, pool, key, jobs, actor, sealed):
    paths = {k:folder/(k+'.json.gz') for k in jobs}
    missing = {k for k,p in paths.items() if not p.exists()}
    check(not sealed or not missing, 'incomplete sealed return archive')
    check(not missing or (pool is not None and not (ROOT/'STOP').exists()), 'return batch stopped')
    check(set(folder.glob('*.json.gz'))<=set(paths.values()),'unexpected return record')
    if missing:
        for k in paths.keys()-missing:
            case,u=jobs[k]
            roll.verify(_read(folder,key,k),case,actor,u)
    # All reference and trial jobs share the existing pool with no per-case barrier.
    futures = {pool.submit(_worker,key,k,case,actor,u):k
               for k,(case,u) in jobs.items() if k in missing}
    try:
        for i,f in enumerate(as_completed(futures),1):
            k = futures[f]
            c.atom(paths[k],f.result())
            print('RETURN_FLIGHT',folder.name,i,len(futures),k,flush=True)
            check(not (ROOT/'STOP').exists(),'STOP')
    except BaseException:
        for f in futures:
            f.cancel()
        raise
    check(set(folder.glob('*.json.gz'))==set(paths.values()), 'return job inventory')
    return {k:file_sha256(p) for k,p in paths.items()}


def _read(folder, key, name):
    data = (folder/(name+'.json.gz')).read_bytes()
    obj = json.loads(gzip.decompress(data), object_pairs_hook=flights._unique_keys)
    check(set(obj)=={'key','name','record'} and obj['key']==key and obj['name']==name,
          'return job binding')
    return obj['record']


def _reference(ref, student, case, actor):
    roll.verify(ref,case,actor)
    data = ref['data']
    fields = ('case_id','seed','G','hit','failure_category','t_end','range_km','V_end','n_switches')
    check(data['plans']==student['plans'] and
          all(student['row'][k]==data['row'][k] for k in fields)
          and [d['obs'] for d in ref['decisions']]==[x[0] for x in student['labels']],
          'NET reference differs from labelled student visit')


OUTCOME_FIELDS = ('G','hit','failure_category','physical_violation','t_end',
                  'dD_km','dV_mps','min_margin','n_switches','wall_s')


def _outcome(record):
    row = record['data']['row']
    return {k:row[k] for k in OUTCOME_FIELDS}


def compare(ref, branch, case, actor, intervention):
    delta = roll.paired(ref,branch,case,actor,intervention)
    a, b = _outcome(ref), _outcome(branch)
    advantage = b['G']-a['G']
    check(np.isfinite(advantage) and advantage==delta['advantage'], 'invalid terminal advantage')
    better = b if advantage>0 else a
    if not delta['request_changed']:
        check(advantage==0 and not delta['execution_changed'] and not delta['trajectory_changed'],
              'nondeterministic unchanged request')
        status = 'unchanged_request'
    elif not advantage:
        status = 'zero'
    elif better['physical_violation'] or better['failure_category'] not in ('COMPLETED_HIT','COMPLETED_MISS'):
        status = 'unsafe_winner'
    else:
        status = 'used'
    evidence = dict(delta, outcome=b, status=status,
                    rescued=bool(b['hit'] and not a['hit']), lost=bool(a['hit'] and not b['hit']))
    example = None
    if status=='used':
        j = intervention['index']
        decision = ref['decisions'][j]
        example = dict(case_id=case['case_id'],index=j,obs=decision['obs'],prev=decision['prev'],
                       base=decision['action'],action=intervention['action'],advantage=advantage)
    return evidence,example


def _schedule_summary(selected):
    planned, actual = Counter(), Counter()
    groups, reasons = Counter(), Counter()
    expected, observed = Counter(), Counter()
    for row in selected:
        group,period = row['group'],row['actual_period']
        lo,hi = SPEC['periods'][period]
        check(lo<=row['index']<=hi,'return schedule clock mismatch')
        moves = 'joint' if row['joint'] else 'axial'
        expected[row['planned_group'],row['planned_period'],moves] += 1
        observed[group,period,moves] += 1
        planned[row['planned_period']] += 1
        actual[period] += 1
        groups[group] += 1
        reasons.update(row['fallback_reasons'])
    check(planned==SPEC['period_quotas'],'return schedule drift')
    support = [dict(group=g,period=p,moves=m,planned=expected[g,p,m],actual=observed[g,p,m],
                    shortfall=max(0,expected[g,p,m]-observed[g,p,m]))
               for g in sorted(SPEC['quotas']) for p in sorted(SPEC['periods']) for m in ('axial','joint')]
    return dict(planned=dict(planned),actual={p:actual[p] for p in planned},
                shortfall={p:max(0,planned[p]-actual[p]) for p in planned},
                group_shortfall={g:max(0,q-groups[g]) for g,q in SPEC['quotas'].items()},
                fallback_reasons=dict(reasons),support=support)


def _reduce(folder,key,selected,fit,actor):
    visits = {p['case']['case_id']:p['student'] for p in fit}
    pairs, examples = [], []
    fields = dict(references=0,branches=0,skipped=0,positive=0,negative=0,zero=0,trainable=0)
    stats = Counter(fields,rescued=0,lost=0)
    # Independent smoke probes do not use the curriculum schedule.
    by_period = {p:Counter(fields) for p in SPEC['periods']} if OPEN and len(selected)==CASES else {}
    failures, reasons, support = Counter(), Counter(), Counter()
    by_group = {}
    for i,row in enumerate(selected):
        case,j = row['case'],row['index']
        head='correction' if j else 'plan'
        support[(row['group'],head,'joint' if row.get('joint') else 'axial')]+=1
        group=by_group.setdefault(row['group'],Counter(references=0))
        group['references']+=1
        ref = _read(folder,key,f'{i:02d}_ref')
        _reference(ref,visits[case['case_id']],case,actor)
        outcomes = []
        counts = Counter(references=1)
        for a,trial in enumerate(row['trials']):
            if trial['skipped'] is not None:
                reasons[trial['skipped']] += 1
                counts['skipped'] += 1
                outcomes.append(dict(status=trial['skipped'],advantage=None))
                continue
            branch = _read(folder,key,f'{i:02d}_{a}')
            value,ex = compare(ref,branch,case,actor,dict(index=j,action=trial['action']))
            outcomes.append(value)
            failures[value['outcome']['failure_category']] += 1
            reasons[value['status']] += 1
            adv = value['advantage']
            counts['branches'] += 1
            sign='positive' if adv>0 else 'negative' if adv<0 else 'zero'
            counts[sign] += 1
            group[sign] += 1
            if ex is not None:
                examples.append(ex)
                counts['trainable'] += 1
        stats.update(counts)
        if by_period:
            by_period[row['actual_period']].update(counts)
        # Independent cases with at least one rescue/loss, not a policy success rate.
        for flag in ('rescued','lost'):
            count=int(any(x.get(flag) for x in outcomes))
            stats[flag]+=count
            group[flag]+=count
        pairs.append(dict(case_id=case['case_id'],group=row['group'],index=j,
                          reference=_outcome(ref),trials=outcomes))
    summary = dict(stats, branch_categories=dict(failures),statuses=dict(reasons),
                   selected=dict(Counter(x['group'] for x in selected)),
                   group_outcomes={k:dict(v) for k,v in by_group.items()},
                   support=[dict(group=g,head=h,moves=m,n=n) for (g,h,m),n in sorted(support.items())],
                   informative_tasks=len({x['case_id'] for x in examples}),
                   eligible_by_head=dict(Counter('correction' if x['index'] else 'plan' for x in examples)))
    if by_period:
        summary['schedule'] = _schedule_summary(selected)
        summary['period_outcomes'] = {p:dict(counts) for p,counts in by_period.items()}
    return dict(summary=summary,pairs=pairs,examples=examples)


def run(pool, experiment, r, actor, fit, *, verify=False, bank=None):
    """Strictly replay even incomplete receipts. Only genuinely absent jobs may run."""
    selected,jobs = design(fit,actor,r)
    folder = ROOT/'returns'/f'r{r:02d}'
    spec = dict(experiment=experiment,round=r,actor=actor,protocol=SPEC,selected=selected)
    if bank is not None:
        check(OPEN,'retests require open profile')
        chosen=memory.schedule(bank,r,selected,jobs,MAX_EXTRA)
        spec.update(memory=dict(protocol=memory.SPEC,queue=digest(bank),chosen=chosen))
    key = digest(spec)
    def write(filename, value):
        path = folder/filename
        if verify:
            check(path.read_bytes()==c.encode(value),'return archive drift '+filename)
        else:
            save(path,value)
    write('jobs.json',dict(spec,key=key))
    sealed = verify or (folder/'receipt.json').exists() or (ROOT/f'fits/r{r:02d}.json').exists()
    if sealed:
        receipt=c.read(folder/'receipt.json')
        check(receipt['key']==key and receipt['n']==len(jobs)+len(receipt.get('retest_files',{}))
              and receipt['files']=={k:file_sha256(folder/(k+'.json.gz')) for k in jobs
                                     if (folder/(k+'.json.gz')).is_file()}
              and len(receipt['files'])==len(jobs),'incomplete or changed return records')
    files = _dispatch(folder,pool,key,jobs,actor,sealed)
    batch = _reduce(folder,key,selected,fit,actor)
    summary = batch['summary']
    n=len(jobs)
    check(n==summary['references']+summary['branches']+(len(chosen) if bank is not None else 0)
          and summary['branches']+summary['skipped']==CASES*ATTEMPTS, 'missing return pair')
    extra={}
    if bank is not None:
        refs, repeats = [], {}
        for i,item in enumerate(chosen):
            ref=_read(folder,key,f'm{i}_ref')
            roll.verify(ref,item['case'],actor)
            refs.append(ref)
            action=memory.project(item,ref)
            if 'intervention' in action:
                repeats[f'm{i}']=(item['case'],action['intervention'])
        subkey=digest([key,files,repeats])
        write('retests.json',dict(key=subkey,flights=repeats))
        extra['retest_files']=_dispatch(folder/'retest',pool,subkey,repeats,actor,sealed)
        if sealed:
            check(receipt.get('retest_files')==extra['retest_files'],'changed retest file')
        n+=len(repeats)
        trials={k:_read(folder/'retest',subkey,k) for k in repeats}
        rows,examples,metrics=memory.evaluate(chosen,refs,trials,actor,compare)
        for row,ref in zip(rows,refs,strict=True):
            row['reference']=_outcome(ref)
            row['reference_G']=row['reference']['G']
            row['collector']=actor
            # Keep current-policy successes even for a zero/unused intervention.
            # These never enter the proposal queue or become advantage labels.
            if row['reference_hit']:
                row['protected_visit']=dict(source=ref['sha256'],
                    observations=[d['obs'] for d in ref['decisions']])
        added=memory.discoveries(r,selected,batch['pairs'])
        next_bank=memory.advance(bank,r,chosen,added)
        sentinels=[dict(case=slot['case'],collector=actor,reference=pair['reference'])
                   for slot,pair in zip(selected,batch['pairs'],strict=True)
                   if slot['student_hit']][:memory.SENTINELS]
        batch['memory']=dict(rows=rows,sentinels=sentinels,added=added,
                             before=digest(bank),after=digest(next_bank))
        summary['memory']=dict(metrics,sha256=digest(batch['memory']),added=len(added),
                               size=len(next_bank),before=digest(bank),after=digest(next_bank))
        batch['examples'].extend(examples)
        check(n<=MAX_EXTRA,'excess retest flights')
    receipt = dict(key=key,n=n,summary=summary,files=files,**extra,
                   batch=digest(batch),examples=digest(batch['examples']))
    write('advantages.json',batch)
    write('receipt.json',receipt)
    print('RETURN_CHECKED',r,summary,flush=True)
    if bank is not None:
        bank[:]=next_bank
    return dict(experiment=experiment,round=r,actor=actor,flights=n,evidence=digest(receipt),
                **({'memory':batch['memory']} if bank is not None else {}),
                summary=summary,examples=batch['examples'],examples_sha256=receipt['examples'])
