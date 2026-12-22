"""Training-only duration diagnostic, separate from the frozen selector and never deployed."""
from .protocol import *
from .rollouts import run_list, normalized_snapshot
from collections import Counter
TAGS=('r-','r+','w-','w+')
STARTS=(96,144,192,240)
def parent(k):
    path=ROOT/'parents'/f'{k}.json.gz'
    manifest=ROOT/'resolved'/f'{k}.json'
    check(read(ROOT/'training_ledger.json')[str(k)]==file_sha256(manifest) and
          read(manifest)['parent']==file_sha256(path),'bad parent')
    return unpack(path)
def design():
    ids=keys('fit')
    info=read(ROOT/'authority.json')
    check(info['table_sha256']['authority.csv']==file_sha256(ROOT/'authority.csv'),'wrong history')
    with (ROOT/'authority.csv').open(encoding='utf-8-sig') as f:
        outcome={int(q['k']):q['base']=='True' for q in csv.DictReader(f)}
    check(set(ids)==set(outcome) and sum(outcome.values())==95,'training only')
    def dist(a,b):
        x,y=(CASES[k]['target'] for k in (a,b))
        return ((x['range_km']-y['range_km'])/50)**2+((x['speed_mps']-y['speed_mps'])/100)**2
    controls={k for k in ids if outcome[k]}
    matches=[]
    for k in sorted(set(ids)-controls):
        h=min(controls,key=lambda z:(dist(k,z),z));controls.remove(h)
        matches.append(dict(miss=k,hit=h,distance2=dist(k,h)))
    return dict(run=identity(),sha=file_sha256(Path(__file__)),policy=PARENT_SHA,
              ledger=digest(read(ROOT/'training_ledger.json')),history=file_sha256(ROOT/'authority.json'),
              cohort=matches,starts=STARTS,tags=TAGS,unavailable='keep current cycle, retry next cycle',
              action='relative to own v15 after replan, never overwrite plan memory',
              match='one nearest training hit without replacement per miss, ascending seed, normalized by target widths',
              purpose='exploratory 4 versus 1 cycle, training only, post-label diagnostics, no training or promotion')
@lru_cache(None)
def ident():
    d=read(ROOT/'duration_design_v2.json')
    check(digest(d)==digest(design()),'different duration setup')
    return digest(d)
def cases():
    ident()
    return [p[k] for p in read(ROOT/'duration_design_v2.json')['cohort'] for k in ['miss','hit']]
def short(k,p,tag):
    if tag not in {a['tag'] for a in p['events'][0]['actions']}:return p['base']
    f=ROOT/'tails'/(task_code(k,96,tag)+'.json.gz')
    check(read(ROOT/'resolved'/f'{k}.json')['files'][f.name]==file_sha256(f),'bad control file')
    return unpack(f)['flight']
def planned(env,actor,plans,tag):
    # Independent extension limited to four 48 s replans, all within phase zero.
    t=int(env.t)
    q=actor.decision_log[-1]
    check(t in STARTS and t==q['t'] and phase(t)==0 and q['retained']==plans[-1][1]
          and actor.morph and env.morph and tag in TAGS,'outside planned window')
    idx=q['action']%len(W)
    direction=1 if tag.endswith('+') else -1
    prev=float(plans[-2][1][0]);r=float(actor.u[0])
    delta=direction*RULE['r_step'] if tag.startswith('r') else 0.
    dw=direction if tag.startswith('w') else 0
    lo=max(float(actor.lo[0]),prev-float(actor.delta[0]))
    hi=min(float(actor.hi[0]),prev+float(actor.delta[0]))
    check(lo-1e-12<=r<=hi+1e-12,'input plan outside bounds')
    proposed=float(np.clip(r+delta,lo,hi))
    if (delta and abs(proposed-r)<1.e-10) or not 0<=idx+dw<len(W):return None
    segment=dict(tag=tag,r=proposed,dw=dw,start=t,end=t+48)
    code,cl,cap=command(env,actor,segment)
    segment.update(initial_action=code,initial_cont_cl=cl,initial_cap=cap)
    return segment
def simulate(k,tag,p):
    c.clear();tic=time.perf_counter()
    env=ca.Flight(CASES[k],True);cl0=env.cl_t
    actor=ca.Student(env,model(15));plans=[];applied=[];segment=None
    while not env.done:
        a=original.step(actor,env,plans)
        t=int(env.t)
        if t in STARTS:
            segment=planned(env,actor,plans,tag)
            if t==96:
                event=state(env,actor,plans)
                event['fingerprint']=normalized_snapshot(env,actor,plans)
                check(event==p['events'][0],'different initial state')
                check(segment==next((act for act in event['actions'] if act['tag']==tag),None),
                      'inconsistent first decision')
            applied.append(dict(t=t,plan=segment))
        if segment and t<segment['end']:a=apply(env,actor,segment)
        env.step(a)
    z=close(env,actor,plans,k,'training_duration_only',tic,cl0)
    return dict(identity=ident(),k=k,tag=tag,flight=z,applied=applied)
def verify(k,tag,p,q):
    check(q['identity']==ident() and q['k']==k and q['tag']==tag,'identity')
    d=q['flight'];verify_roll(d,k)
    a=short(k,p,tag)
    for key,n in [('requests',12),('execution',48),('steps',48),('plans',3)]:
        check(a[key][:n]==d[key][:n],'48s matched control mismatch '+key)
    check([x['t'] for x in q['applied']]==[t for t in STARTS if t<=d['requests'][-1]['t']],'missing decision')
    chosen={x['t']:x['plan'] for x in q['applied']}
    for t,plan in chosen.items():
        if plan is not None:
            check(plan['start']==t and plan['end']==t+48 and plan['tag']==tag,'wrong time or action')
            check(d['requests'][t//12]['action']==plan['initial_action'],'wrong action')
    for r in d['requests']:
        segment=chosen.get(48*(int(r['t'])//48))
        check(('intervention' in r)==bool(segment),'unexpected override')
        if segment is not None:
            check(r['action']%6-r['base_action']%6==segment['dw'] and r['intervention']==tag and
                  r['executed_capped_r']<=segment['r']+1.e-12,'wrong application')
    if not any(chosen.values()):original.equivalence(p['base'],d)
    return a['row'],d['row']
def task(x):
    k,tag=x
    check(k in cases() and tag in TAGS,'diagnostic outside training split')
    p=parent(k)
    file=ROOT/'duration'/f'{k}_{tag}.json.gz'
    if not file.exists():
        z=simulate(k,tag,p);verify(k,tag,p,z);save(file,z)
    shortrow,longrow=verify(k,tag,p,unpack(file))
    return k,tag,shortrow['hit'],longrow['hit'],longrow['failure_category']
def report():
    ids=cases();rows=[];hashes={}
    check(len(set(ids))==len(ids)==50,'duplicates')
    check(len(list((ROOT/'duration').glob('*.json.gz')))==len(ids)*len(TAGS),'wrong denominator')
    for k in ids:
        p=parent(k);r=p['base']['row']
        for tag in TAGS:
            file=ROOT/'duration'/f'{k}_{tag}.json.gz'
            z=unpack(file);a,b=verify(k,tag,p,z);hashes[file.name]=file_sha256(file)
            rows.append(dict(k=k,tag=tag,n=sum(s['plan'] is not None for s in z['applied']),
               base=r['hit'],single=a['hit'],repeated=b['hit'],D0=r['dD_km'],V0=r['dV_mps'],G0=r['G'],
               D1=a['dD_km'],V1=a['dV_mps'],G1=a['G'],D4=b['dD_km'],V4=b['dV_mps'],G4=b['G'],
               end=b['t_end'],category=b['failure_category'],margin=b['min_margin'],
               failed=b['failed'],physical=b['physical_violation'],seconds=b['wall_s']))
    def group(rr):
        hits={s:sorted({r['k'] for r in rr if not r['base'] and r[s]}) for s in ('single','repeated')}
        lost={s:sorted({r['k'] for r in rr if r['base'] and not r[s]}) for s in ('single','repeated')}
        return dict(n=len(rr),hit_gains=hits,hit_losses=lost,categories=dict(Counter(r['category'] for r in rr)),
            failed=sum(r['failed'] for r in rr),physical=sum(r['physical'] for r in rr),
            one_mean_delta=float(np.mean([r['G1']-r['G0'] for r in rr])),
            four_mean_delta=float(np.mean([r['G4']-r['G0'] for r in rr])),
            no_action=sum(r['n']==0 for r in rr))
    write_table('duration_pairs.csv',rows)
    prev=set(read(ROOT/'timing_summary.json')['current']['rescue_ids'])
    low=set(read(ROOT/'timing_summary.json')['low7']['ids'])
    s=group(rows);rescued=set(s['hit_gains']['repeated'])
    s.update(additional=sorted(rescued-prev),low7=sorted(rescued&low),
           long_short=sorted({r['k'] for r in rows if r['D0']< -10 and r['repeated']}),
           families={tag:group([r for r in rows if r['tag']==tag]) for tag in TAGS},
           sha256=hashes,identity=ident(),test_access=False,diagnostic_only=True)
    save(ROOT/'duration_report.json',s)
    print({k:v for k,v in s.items()if k not in ('sha256','families')},flush=True)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='seal':
        save(ROOT/'duration_design_v2.json',design());print(ident())
    elif mode=='probe':
        run_list([(k,t)for k in cases()[:2] for t in TAGS],task,n=2)
    elif mode=='run':
        run_list([(k,t) for k in cases() for t in TAGS],task);report()
    elif mode=='verify':report()
    else:raise ValueError(mode)
