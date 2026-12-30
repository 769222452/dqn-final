"""Attribute discordant cases to the first changed control and plant response."""
from results76 import *
from raw76 import first_difference,load_raw

def marked(block,arms):
    return len({(block[k]['hit'],block[k]['violation'],block[k]['time']<1200,block[k]['reason'])for k in arms})>1

def go(role):
    arms=('J','F','L') if role in ('refine','bridge','timing')else ('J','L')
    check(role in ('refine','bridge','timing','check'),'unknown role')
    spec,m,rows=load76(role)
    requested=[s for s,r in rows.items() if marked(r,arms)]
    if not requested:
        print('No discordance',role)
        return
    raw=load_raw(role,'changes')
    check(set(raw)=={s+'_'+n for s in requested for n in arms},'missing discordant cases')
    report=[]
    for s in sorted(requested):
        for a in arms[:-1]:
            u=raw[s+'_'+a];v=raw[s+'_L']
            r,t=rows[s][a],rows[s]['L']
            info=first_difference(u,v)
            values=('d','v','q_peak_kpa','trigger','time','reason','hit','intervention','G')
            report.append(dict(seed=s,tile=r['tile'],D=next(x['target_range_km']for x in spec['tasks']if x['seed']==s),
               V=next(x['target_speed_mps']for x in spec['tasks']if x['seed']==s),ref=a,**info,
               **{label+'_'+name:w[name]for name in values for label,w in [('baseline',r),('candidate',t)]},
               before_sha=r['sha'],after_sha=t['sha']))
    for v in report[:12]:
        print(v['seed'],v['ref'],*[v[k]for k in ('candidate_intervention','plan_s','gear_s','certified_cl_s','geometry_s','physical_s')],
            *[round(v[k],3)for k in ('baseline_d','baseline_v','candidate_d','candidate_v','baseline_q_peak_kpa','candidate_q_peak_kpa')])
    table(ROOT/'paired'/role/'discordant_traces.csv',report)

if __name__=='__main__':go(sys.argv[1])
