"""Compare v15 vs actual certified witnesses and single-window maneuver authority."""
from .protocol import *
from adjacent17.common import archive, evidence
from collections import defaultdict,Counter

def error(d,v):
    return max(abs(float(d))/5.,abs(float(v))/25.)
def group(d,v):
    return ('D' if abs(float(d))>5 else '')+('V' if abs(float(v))>25 else '') or 'hit'
def summarize(k,x,scheme):
    r=x['row']
    evidence(r,CASES[k])
    return dict(k=k,scheme=scheme,source=digest(x),hit=r['hit'],failed=r['failed'],category=r['failure_category'],
                G=r['G'],dD=r['dD_km'],dV=r['dV_mps'],target_d=r['target_range_km'],target_v=r['target_speed_mps'],
                min_margin=r['min_margin'],switches=r['n_switches'],
                w_mean=float(np.mean([q['requested_w'] for q in x['requests']])),
                w_early=float(np.mean([q['requested_w'] for q in x['requests'] if q['t']<408])),
                w_late=float(np.mean([q['requested_w'] for q in x['requests'] if q['t']>=804])))
def history():
    fit=set(keys('fit'))
    h=defaultdict(list)
    for i in range(16):
        source=archive(i+1) if i<15 else ((k,unpack(ROOT/'parents'/f'{k}.json.gz')['base'])for k in sorted(fit))
        group_ids=set()
        for k,x in source:
            if k not in fit:continue
            check(k not in group_ids,'duplicate')
            group_ids.add(k)
            h[k].append(summarize(k,x,'teacher' if i==0 else f'v{i}'))
        check(group_ids==fit,'history incomplete')
        print(i,len(group_ids),sum(x[-1]['hit'] for x in h.values()),flush=True)
    return h
def main():
    h=history()
    check(len(h)==120 and all(len(s)==16 for s in h.values()),'panel')
    write_table('training_witnesses.csv',[r for k in sorted(h) for r in h[k]])
    low=set(read(ROOT/'timing_summary.json')['low7']['ids'])
    with (ROOT/'pair_audit.csv').open(encoding='utf-8-sig') as f:branches=list(csv.DictReader(f))
    check(len(branches)==3364 and len(low)==7,'audit incomplete')
    rows=[]
    for k,series in sorted(h.items()):
        b=series[-1]
        a=[r for r in branches if int(r['k'])==k]
        check(a and all(r['failed']=='False' for r in a),'unexpected incomplete flights')
        vals=[(float(r['dD_km']),float(r['dV_mps']),r['t'],r['tag'])for r in a]
        orig=(b['dD'],b['dV'],'','keep')
        options=[orig]+vals
        best=min(options,key=lambda p:error(*p[:2]))
        hit=error(*best[:2])<=1.
        wit=[s['scheme'] for s in series[:-1] if s['hit']]
        rows.append(dict(k=k,base=b['hit'],low7=k in low,group=group(*orig[:2]),
              teacher=series[0]['hit'],older_student=any(s['hit'] for s in series[1:15]),
              witness=len(wit)>0,witness_count=len(wit),versions=' '.join(wit),
              old_w_mean=min([s['w_mean'] for s in series[:-1] if s['hit']],default=None),
              w_mean=b['w_mean'],n=len(a),D0=b['dD'],V0=b['dV'],e0=error(*orig[:2]),
              delta_D_max=max(p[0] for p in options)-b['dD'],
              delta_D_min=min(p[0] for p in options)-b['dD'],
              delta_V_max=max(p[1] for p in options)-b['dV'],
              delta_V_min=min(p[1] for p in options)-b['dV'],
              range_ok=any(abs(p[0])<=5 for p in options),speed_ok=any(abs(p[1])<=25 for p in options),
              both_ok=hit,best_D=best[0],best_V=best[1],e1=error(*best[:2]),best_time=best[2],best_action=best[3]))
    write_table('authority.csv',rows)
    def stat(items):
        def count(col):return sum(int(r[col]) for r in items)
        ans={col:count(col) for col in ('teacher','older_student','witness','range_ok','speed_ok','both_ok')}
        ans.update(n=len(items),by_error=dict(Counter(r['group'] for r in items)),
            has_prior_hit_still_missed=[r['k'] for r in items if r['witness'] and not r['both_ok']],
            no_witness=[r['k']for r in items if not r['witness'] and not r['both_ok']],
            D_short=sum(r['D0'] < -5 for r in items),
            base_median_D=float(np.median([r['D0'] for r in items])),
            base_median_V=float(np.median([r['V0'] for r in items])),
            median_D_add=float(np.median([r['delta_D_max']for r in items])),
            max_D_add=max(r['delta_D_max'] for r in items),
            median_e0=float(np.median([r['e0'] for r in items])),median_e1=float(np.median([r['e1'] for r in items])),
            separately_not_jointly=[r['k'] for r in items if r['range_ok'] and r['speed_ok'] and not r['both_ok']])
        return ans
    miss=[r for r in rows if not r['base']]
    check(len(miss)==25 and all(not r['base'] for r in rows if r['low7']),'historical split')
    s=dict(run=identity(),n=120,miss=stat(miss),low7=stat([r for r in miss if r['low7']]),
           short=stat([r for r in miss if r['D0'] < -5]),
           far_short=stat([r for r in miss if r['D0'] < -10]),
           table_sha256={name:file_sha256(ROOT/name)for name in ('training_witnesses.csv','authority.csv')})
    save(ROOT/'authority.json',s)
    print(s['miss'],flush=True)
if __name__=='__main__':main()
