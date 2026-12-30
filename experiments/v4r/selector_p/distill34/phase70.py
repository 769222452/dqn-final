"""Trace diagnosed short-range failures by speed. Post hoc, never used by a policy.
No new simulations. Jobs and terminal ledgers stay read-only.
"""
from statistics import median as med
import math
from bench import D, read, readt, save, table, sha, check, unpack, verified, row
from shortage68 import verify, short, DIRS

CUTS = (576, 624, 768, 816, 1008, 1200)
OUT = D/'reports/phase70'


def endpoint(d, x, r, k):
    """Require aligned complete data for the reported strata. Never discard a failure."""
    s, p = d['steps'], d['requests']
    check(len(s) == 400 and len(p) == 100 and r['time'] == 1200, 'incomplete flight')
    check(r['reason'] in ('COMPLETED_HIT', 'COMPLETED_MISS') and not r['violation'], 'bad terminal')
    check(all((v[0], v[1]) == (3*i, 3*i+3) and v[7] == p[i//4]['requested_w']
              and all(map(math.isfinite, v[2:6])) for i,v in enumerate(s)), 'clock/state')
    check(all(a['t'] == i*12 and any(abs(a['requested_w']-j/5)<1e-10 for j in range(6))
              for i,a in enumerate(p)), 'request')
    check(abs(s[-1][5]/1000 - float(x['target_km']) - r['d']) < 1e-7 and
          abs(s[-1][3] - float(x['target_mps']) - r['v']) < 1e-7, 'endpoint')
    check(all(float(x[k+'_'+a]) == r[a] for a in ('d','v','G','hit','time')), 'index mismatch')


def window(d, begin, end):
    check(0 <= begin < end <= 1200 and not begin%12 and not end%12, 'window')
    p = d['requests'][begin//12:end//12]
    s = d['steps'][end//3-1]
    return dict(km=s[5]/1000, v=s[3], h=s[2], zero=sum(a['requested_w']==0 for a in p)/len(p),
                mean_w=sum(a['requested_w']for a in p)/len(p), n_requests=len(p),
                n_switch=s[10]-(d['steps'][begin//3-1][10] if begin else 0))


def paired(x, group, raw, band):
    # Only the paired student branches have a guaranteed common physical prefix.
    a, b = raw['I'], raw['J']
    check(a['steps'][:192] == b['steps'][:192] and a['requests'][:48] == b['requests'][:48],
          'student prefix mismatch')
    rows=[]
    for start,end in zip((0,)+CUTS, CUTS):
        entry=dict(group=group, seed=x['seed'], band=band, choice=x['choice'], start=start, end=end)
        for k in 'ITJ':
            entry.update({k+'_'+f:v for f,v in window(raw[k],start,end).items()})
        for f in ('km','v','h','zero','mean_w','n_switch'):
            entry['diff_'+f] = entry['J_'+f]-entry['I_'+f]
        rows.append(entry)
    case=dict(group=group, seed=x['seed'], band=band, choice=x['choice'],
              physical_s=x['physical_s'], target_km=float(x['target_km']), target_v=float(x['target_mps']))
    for k in 'ITJ':
        seg=window(raw[k],576,1200)
        case.update({k+'_'+f:float(x[k+'_'+f]) for f in ('d','v','G','hit')})
        case.update({k+'_'+f:seg[f] for f in ('zero','mean_w','n_switch')})
        case[k+'_avg_required_mps']=(case['target_km'] - rows[0][k+'_km'])*1000/624
        case[k+'_extra_km']=max(0, abs(case[k+'_d'])-5)
        case[k+'_extra_v']=max(0, abs(case[k+'_v'])-25)
    for f in ('d','v','extra_km','extra_v'):
        case['diff_'+f]=case['J_'+f]-case['I_'+f]
    check(abs(case['diff_d']-rows[-1]['diff_km'])<1e-7 and
          abs(case['diff_v']-rows[-1]['diff_v'])<1e-7, 'wrong sign')
    return case,rows


def statistics(cases, phases):
    check(len(cases)>0 and len({x['seed']for x in cases})==len(cases), 'missing or duplicate')
    check(len(phases)==len(CUTS)*len(cases), 'phase count')
    sums=[]; tracks=[]
    for g,b in sorted(set((x['group'],x['band']) for x in cases)):
        sub=[r for r in cases if (r['group'],r['band'])==(g,b)]
        s=dict(group=g,band=b,n=len(sub),recovered=sum(int(r['J_hit'])for r in sub),
               physical_changed=sum(bool(r['physical_s']) for r in sub),
               range_gap_narrowed=sum(r['diff_extra_km'] < -1e-7 for r in sub),
               speed_gap_widened=sum(r['diff_extra_v'] > 1e-7 for r in sub),
               both_gap_narrowed=sum(r['diff_extra_km'] < -1e-7 and r['diff_extra_v'] < -1e-7 for r in sub),
               range_ok_slow=sum(abs(r['J_d'])<=5 and r['J_v']< -25 for r in sub),
               improved_range_lost_speed=sum(r['diff_extra_km']< -1e-7 and r['diff_extra_v']>1e-7 for r in sub))
        for k in 'ITJ':
            s[k+'_all_zero']=sum(r[k+'_zero']==1 for r in sub)
            s[k+'_late_zero_share']=sum(r[k+'_zero'] for r in sub)/len(sub)
            s[k+'_late_no_switch']=sum(r[k+'_n_switch']==0 for r in sub)
        for f in sub[0]:
            if f not in ('group','seed','band','choice','physical_s') and not f.endswith('_hit'):
                s['median_'+f]=med(r[f] for r in sub)
        sums.append(s)
        for end in CUTS:
            v=[r for r in phases if (r['group'],r['band'],r['end'])==(g,b,end)]
            check({x['seed'] for x in sub}=={x['seed']for x in v} and len(v)==len(sub), 'phase IDs')
            t=dict(group=g,band=b,n=len(v),start=v[0]['start'],end=end)
            for f in v[0]:
                if f not in ('group','seed','band','choice','start','end'):
                    t['median_'+f]=med(r[f] for r in v)
            tracks.append(t)
    return sums,tracks


def main():
    cases=[]; phases=[]; inputs={}
    for g in ('confirm','focus_confirm'):
        path=D/'reports'/('casebook59_'+g)
        pr=read(path/'receipt.json')
        src=verified(g); dst=verified('eval_confirm_'+g)
        check(pr['files']['cases.csv']==sha((path/'cases.csv').read_bytes()) and
              (src[0],dst[0])==(pr['source']['baseline'],pr['source']['final']),'source hash')
        inputs[g]=sha((path/'receipt.json').read_bytes())
        allrows=[verify(x) for x in readt(path/'cases.csv')]
        check(len(allrows)==len({r['seed']for r in allrows})==pr['all_cases']['n'],'denominator')
        rows=[z for z in allrows if short(z,10,math.inf)]
        for x in rows:
            raw={}
            for k in 'ITJ':
                uid,records = dst if k=='J' else src
                key=x['seed']+'_'+k
                v=unpack(uid,key,records[key]['sha'])
                r=row(v)
                check(all(records[key][f]==w for f,w in r.items()), 'raw ledger')
                raw[k]=v['data']
                endpoint(raw[k],x,r,k)
            case,trace=paired(x,g,raw,DIRS[x['direction']])
            cases.append(case); phases.extend(trace)
        print(g,len(rows))
    sums,tracks=statistics(cases,phases)
    data={'cases.csv':cases,'summary.csv':sums,'tracked.csv':phases,'median_profiles.csv':tracks}
    for name,rows in data.items():
        table(OUT/name,rows)
    save(OUT/'receipt.json',dict(inputs=inputs,n=len(cases),roles='ITJ',post_hoc=True,
         code=sha((D/'phase70.py').read_bytes()), files={name:sha((OUT/name).read_bytes())for name in data}))


if __name__=='__main__': main()
