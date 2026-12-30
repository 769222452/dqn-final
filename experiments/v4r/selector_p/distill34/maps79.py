"""Recount each historical map from its own published cases. No estimated cells."""
from bench import *
from collections import defaultdict
OUT=WORK.parent/'汇报图_20261230'
G=WORK/'curriculum_ops'
Q=G/'paired_open_maps_20261226'
OLD=G/'open100_96_20261224'
STUDIES={'fixed38':(Q/'results_fixed/map',Q/'results_fixed/open',38),
         'morph17':(OLD/'rectangle100/validated',OLD/'frozen',17),
         'morph03':(Q/'results_morph/map',Q/'results_morph/open',3)}
def source(name):
    p,m,t=STUDIES[name]
    s=read(p/'summary.json');ids=read(p/'identity.json');f=read(m/'frozen.json')
    stamp=read(p/'complete.json')['files']
    for file in ('cases.csv','tiles.csv','summary.json','identity.json'):
        check(sha((p/file).read_bytes())==stamp[file],'bad data '+name+file)
    check(t==f['accepted'][-1] and f['applied']==s['policy'] and ids['id']==s['id'],'model identity')
    rows=Counter()
    panel={}
    totals=Counter()
    with (p/'cases.csv').open(encoding='utf-8-sig') as file:
        for r in csv.DictReader(file):
            k=r['seed']
            d,v=float(r['target_range_km']),float(r['target_speed_mps'])
            i,j=math.floor((d-2187.5)/12.5),math.floor((v-1325.)/25.)
            check(k not in panel and r['case_id']=='cv17_evaluation_'+k+'_0' and r['scenario_id']=='L2_'+k and
                  r['level']=='L2' and r['policy_sha256']==f['applied'] and r['tile']=='x%dy%d'%(i,j),'case id')
            hit=int(r['hit']=='True')
            check(r['hit']in ('True','False') and hit==(r['failure_category']=='COMPLETED_HIT')==
                  (r['reason']=='END' and float(r['t_end'])==1200. and not r['failed']=='True'
                   and r['physical_violation']=='False' and abs(float(r['dD_km']))<=5.
                   and abs(float(r['dV_mps']))<=25.),'hit rule')
            check(name!='fixed38' or float(r['n_switches'])==0,'fixed arm changed')
            rows[i,j,'n']+=1
            rows[i,j,'h']+=hit
            totals[r['failure_category']]+=1
            panel[k]=(d,v,hit)
    check(s['overall']['n']==len(panel)==65000 and s['overall']['categories']==totals,'panel totals')
    grid={}
    for c in readt(p/'tiles.csv'):
        i,j=int(c['x']),int(c['y'])
        check((i,j)not in grid and int(c['n'])==rows[i,j,'n']==100 and
            int(c['hits'])==rows[i,j,'h'] and float(c['hit_rate'])==int(c['hits'])/100.,'tile counts')
        grid[i,j]=int(c['hits'])
    check(set(grid)=={(i,j) for i in range(-9,17)for j in range(-6,19)},'rectangle')
    stats=dict(round=t,policy=s['policy'],hits=sum(grid.values()),total=len(panel),
               percent=100.*sum(grid.values())/len(panel),levels={str(k):sum(y>=k for y in grid.values())
               for k in (1,50,80,90,95,100)},files={k:stamp[k]for k in ('cases.csv','tiles.csv','summary.json','identity.json')},
               path=str(p.relative_to(WORK)),categories=totals)
    print(name,stats['hits'],stats['percent'],stats['levels'],flush=True)
    return panel,grid,stats

def run():
    panels={};grids={};stats={}
    for name in STUDIES:
        panels[name],grids[name],stats[name]=source(name)
    a,b,c=panels.values()
    check(set(a).isdisjoint(b) and set(a)==set(c) and all(a[k][:2]==c[k][:2]for k in a),'pairing')
    counts=Counter(str(a[k][2])+str(c[k][2])for k in a)
    check(sum(counts.values())==65000,'missing')
    print('matched',counts)
    table(OUT/'grid.csv',[dict(range_lo_km=i*12.5+2187.5,range_hi_km=i*12.5+2200.,
         speed_lo_mps=1325+25*j,speed_hi_mps=1350+25*j,n_each=100,**{n:v[i,j] for n,v in grids.items()})
         for i,j in sorted(grids['fixed38'])])
    save(OUT/'sources.json',dict(maps=stats,matched_R38_R03=counts,paired_R38_R17=False))
if __name__=='__main__':run()
