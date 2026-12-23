"""Count distinct realized paths and localize divergence. A policy is never learned here."""
from .stats import *
def signature(d):
    return digest(dict(state=[s[:6]for s in d['steps']],execution=[(s['t'],s['source'],s['target'],s['certified_cl'])for s in d['execution']]))
def main():
    signatures=[];summary=[];events=[]
    for k in CORE:
        zero=get('zero',k);seen={};hits=set()
        for m in PROBES:
            d=get(m,k)
            h=signature(d)
            is_hit=d['row']['hit']
            if is_hit:hits.add(h)
            if h not in seen:seen[h]=m
            signatures.append(dict(seed=k,arm=m,equivalent_to=seen[h],hit=int(is_hit),physical_path_hash=h))
            if m not in ['zero','p114','p116','p117','p015']:continue
            for t in [48,96,192,384,576,768,816,960,1104,1152,1200]:
                s=d['steps'][t//3-1];b=zero['steps'][t//3-1]
                check(s[1]==b[1]==t,'step')
                events.append(dict(seed=k,arm=m,t=t,range_km=s[5]/1000,speed_mps=s[3],altitude_km=s[2]/1000,
                    distance_change_km=(s[5]-b[5])/1000,velocity_change_mps=s[3]-b[3],height_change_m=s[2]-b[2],
                    preceding_request=d['execution'][t//3-1]['requested_w'],w_plan=d['plans'][(t-1)//48][1][5],
                    n_switches=s[10]))
        summary.append(dict(seed=k,flights=len(PROBES),distinct=len(seen),hits=sum(x['hit']for x in signatures if x['seed']==k),distinct_hits=len(hits)))
    table('physical_paths.csv',signatures);table('path_counts.csv',summary);table('phase_contrasts.csv',events)
    print(summary)
    for r in events:
        if r['arm']=='p116'and r['t']in (768,1152,1200):
            print(r['seed'],r['t'],round(r['distance_change_km'],3),round(r['velocity_change_mps'],2),r['n_switches'])
if __name__=='__main__':main()