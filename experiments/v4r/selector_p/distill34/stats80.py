"""Strict paired summaries for predeclared, balanced, zero-start full panels.

Whole L2 trajectories are the sampling unit. Grid counts remain fixed. All
methods are sampled together in every resample. No treatment of historical
changes as if they were independent, randomly sampled observations.
"""
from results76 import *
from collections import defaultdict
from scipy.stats import binomtest
import cohort77
BAD=('CERTIFICATION_REJECTED','EXECUTION_REJECTED')
REPS=20000
RSEED=76480017

def machine(tag):
    spec,r=bundle(tag)
    with tarfile.open(STORE/(r['key']+'_receipts.tar')) as z:
        t=json.load(z.extractfile('result/linux.json'))
        b=t['driver']['binding']
        check(t['driver']['id']==digest(b) and b['package']==r['bundle'],'missing code binding')
        check(t['platform']=='Linux' and t['workers']==48 and t['threads']==1,'workers')
        del b['package'],t['driver']['id']
    return t
def validate_endpoint(r):
    verify_row(r)
    check(type(r['hit'])is int and type(r['violation'])is int,'binary flags required')
    check(r['reason']in ('COMPLETED_HIT','COMPLETED_MISS','PHYSICAL_CONSTRAINT_VIOLATION',
                        'CERTIFICATION_REJECTED','EXECUTION_REJECTED','AERO_DOMAIN_EXIT','OTHER_FAILURE'),
                        'unmapped result '+r['reason'])
    check((r['reason']in ('COMPLETED_HIT','COMPLETED_MISS'))==(r['time']==1200. and
          r['final_signal']=='END' and not r['violation']),'end signal')
    check((r['reason']=='PHYSICAL_CONSTRAINT_VIOLATION')==bool(r['violation']),'violation category')
    check(r['passed']<=r['certificates'] and 0.<=r['q_peak_kpa'] and
        all(type(r[k])is int and r[k]>=0 for k in ('passed','certificates','switch','truth_violating_steps')),'counts')
    check(not r['hit'] or r['G']==1.,'reward consistency')
    if r['time']==1200. and r['final_signal']=='END':
        check(r['certificates']==r['passed']==400,'full execution')
    return r

def check_panel(spec,db,split):
    check(split in ('dev','check'),'wrong stage')
    check(cohort77.split(split)==spec['tasks'] and len(db)==len(spec['tasks']),'frozen panel drift')
    arms=spec['arms']
    check(len(set(arms))==len(arms) and 'J'in arms,'ambiguous panel')
    check(len({(x['target_range_km'],x['target_speed_mps'])for x in spec['tasks']})==len(db),'duplicate target')
    for x in spec['tasks']:
        s=x['seed']
        check(set(db[s])==set(arms),'missing method')
        for a in arms:
            r=validate_endpoint(db[s][a])
            check((r['task'],r['tile'],r['seed'],r['method'])==(x['task'],x['tile'],s,a),'mismatched pair')
    return True

def balanced_indices(tiles):
    pos=defaultdict(list)
    for i,t in enumerate(tiles):pos[t].append(i)
    check(len(set(map(len,pos.values())))==1 and len(pos)>0,'unbalanced strata')
    order=np.array([pos[t]for t in sorted(pos)],int)
    check(order.shape[1]>1,'single subject per cell')
    return order

def bootstrap(v,tiles,reps=REPS,seed=RSEED):
    v=np.asarray(v,float)
    check(v.ndim==2 and len(v)==len(tiles) and bool(np.isfinite(v).all()) and
          reps>=100 and type(reps)is int,'invalid paired data')
    o=balanced_indices(tiles)
    rng=np.random.default_rng([seed,o.size,o.shape[0]])
    # One set of paired indices for every column including arm means and contrasts.
    draws=np.empty((reps,v.shape[1]))
    for lo in range(0,reps,128):
        n=min(reps-lo,128)
        local=rng.integers(0,o.shape[1],size=(n,*o.shape))
        selected=np.take_along_axis(o[None,:,:],local,2).reshape(n,-1)
        weights=np.bincount((np.arange(n)[:,None]*o.size+selected).ravel(),
                            minlength=n*o.size).reshape(n,o.size)
        draws[lo:lo+n]=(weights@v)/o.size
    return np.quantile(draws,[.025,.975],axis=0)

def exact_p(win,loss):
    check(type(win)is int and type(loss)is int and min(win,loss)>=0,'noninteger outcome')
    return 1. if win+loss==0 else float(binomtest(win,win+loss,p=.5,alternative='two-sided').pvalue)
def signature(r):
    return dict(terminal=r['time']==1200. and r['final_signal']=='END',
                early=r['time']<1200.,rejected=r['reason']in BAD,unsafe=bool(r['violation']),
                q=r['q_peak_kpa']>80.,small_q_margin=r['q_margin']<.01)
def paired(left,right):
    check(len(left)==len(right)>0,'missing matched cases')
    d=Counter()
    for a,b in zip(left,right):
        check((a['seed'],a['tile'],a['task'])==(b['seed'],b['tile'],b['task']),'permuted cases')
        d['win']+=int(b['hit']>a['hit'])
        d['loss']+=int(b['hit']<a['hit'])
        d['shared']+=int(a['hit']and b['hit'])
        d['both_failed']+=int(not(a['hit']or b['hit']))
        sa,sb=signature(a),signature(b)
        for k in ('unsafe','early','rejected','q','small_q_margin'):
            d['new_'+k]+=int(sb[k]and not sa[k])
            d['removed_'+k]+=int(sa[k]and not sb[k])
        d['changed_actions']+=int(a['actions']!=b['actions'])
        d['changed_recorded_steps']+=int(a['plant']!=b['plant'])
        d['g_pos']+=int(b['G']>a['G']);d['g_neg']+=int(b['G']<a['G']);d['g_equal']+=int(b['G']==a['G'])
    n=len(left)
    check(d['win']+d['loss']+d['shared']+d['both_failed']==d['g_pos']+d['g_neg']+d['g_equal']==n,'pair denominator')
    return dict(n=n,**d,net=d['win']-d['loss'],paired_p=exact_p(d['win'],d['loss']))
def arm_stats(arm,rows):
    n=len(rows)
    check(n==len({x['seed'] for x in rows}),'duplicate subjects')
    full=[r for r in rows if signature(r)['terminal']]
    def mae(k):return float(np.mean([abs(x[k])for x in full]))if full else None
    def mean(k):return math.fsum(x[k]for x in rows)/n
    stats=dict(arm=arm,n=n,hit=sum(q['hit'] for q in rows),hit_rate=mean('hit'),mean_G=mean('G'),
        **{k:sum(signature(x)[k]for x in rows)for k in signature(rows[0])},
        terminal_only_D_mae=mae('d'),terminal_only_V_mae=mae('v'),
        max_q=max(x['q_peak_kpa']for x in rows),mean_q=mean('q_peak_kpa'),min_margin=min(x['margin']for x in rows),
        mean_switch=mean('switch'),mean_sim_s=mean('sim_s'),p95_sim_s=float(np.quantile([x['sim_s']for x in rows],.95)),
        mean_extra_s=mean('extra_s'),timing_note='wrapper component only' if arm not in ('I','T')else 'wrapper not applicable')
    return stats

def build_stats(db,arms,pairs):
    order=sorted(db)
    blocks={a:[db[s][a]for s in order]for a in arms}
    tiles=[r['tile']for r in blocks['J']]
    arrays={a:np.array([(r['hit'],r['G'])for r in v],float)for a,v in blocks.items()}
    check(len(pairs)==len(set(pairs)) and all(l!=r for l,r in pairs),'nonunique comparisons')
    arm_tables=[arm_stats(a,blocks[a])for a in arms]
    cmp_tables=[dict(ref=l,alt=r,**paired(blocks[l],blocks[r]))for l,r in pairs]
    values=np.hstack([arrays[a]for a in arms]+[arrays[r]-arrays[l]for l,r in pairs])
    low,hi=bootstrap(values,tiles)
    means=values.mean(0)
    for i,row in enumerate(arm_tables+cmp_tables):
        for j,name in enumerate(('hit_rate','mean_G')):
            k=2*i+j
            row.update({name:float(means[k]),name+'_low':float(low[k]),name+'_high':float(hi[k])})
    return arm_tables,cmp_tables

def training_strata(row):
    return ('I' if row['I']['hit'] else '_')+('T' if row['T']['hit']else '_')
def analyze(tag,split,pairs):
    spec,meta,db=load76(tag,True)
    check(machine(tag)==machine('learn'),'platform differs')
    check_panel(spec,db,split)
    arms=spec['arms']
    out=ROOT/'paired'/tag
    totals,comparisons=build_stats(db,arms,pairs)
    rows=[];diff=[];grid=defaultdict(list);notes={}
    for x in spec['tasks']:
        s=x['seed']
        for k,r in db[s].items():
            short={q:v for q,v in r.items()if q not in ('obs','events')}
            rows.append(dict(**short,target_km=x['target_range_km'],target_speed=x['target_speed_mps']))
            grid[(x['tile'],k)].append(r)
        for l,r in pairs:
            a,b=db[s][l],db[s][r]
            if a['hit']!=b['hit'] or a['violation']!=b['violation'] or a['time']!=b['time'] or a['reason']!=b['reason']:
                diff.append(dict(seed=s,tile=x['tile'],target_km=x['target_range_km'],target_speed=x['target_speed_mps'],
                    ref=l,alt=r,**compare(a,b),**{name+'_'+k:y[k]for name,y in [('a',a),('b',b)]
                    for k in ['hit','G','d','v','time','reason','violations','q_peak_kpa','trigger','intervention']}))
    cells=[dict(tile=t,arm=a,count=len(rs),hits=sum(x['hit']for x in rs),problems=sum(x['violation']for x in rs),
              early=sum(x['time']<1200. for x in rs)) for (t,a),rs in sorted(grid.items())]
    if {'I','T'}<=set(arms):
        for z in ('IT','I_','_T','__'):
            group=[u for u in db.values() if training_strata(u)==z]
            notes[z]=dict(n=len(group),**{a:sum(r[a]['hit']for r in group)for a in arms})
        check(sum(b['n'] for b in notes.values())==len(db),'overlap')
    table(out/'endpoints.csv',rows);table(out/'grid.csv',cells)
    table(out/'arms.csv',totals);table(out/'contrasts.csv',comparisons)
    if diff:table(out/'discordant.csv',diff)
    save(out/'provenance.json',dict(sampling='fixed grid within-tile paired bootstrap',seed=RSEED,
       resamples=REPS,mc=digest(machine(tag)),records=meta['records'],uid=meta['uid'],job=meta['job'],study=digest(spec),
       groups=notes,run=meta['elapsed'],workers=len(meta['workers']),discordant=len(diff),
       groups_note='I and T mark success of original student and teacher. Each cell reports the count of hits.'))
    for r in totals:
        print(r['arm'],r['hit'],r['n'],r['unsafe'],r['rejected'],round(r['mean_G'],5),round(r['max_q'],3))
    for c in comparisons:
        print(c['ref'],c['alt'],'+',c['win'],'-',c['loss'],'unsafe',c['new_unsafe'],'early',c['new_early'],
              'CI',*[round(100*c[k],3) for k in ('hit_rate_low','hit_rate_high')], 'p',round(c['paired_p'],6))
    print(notes)
    return totals,comparisons,notes
