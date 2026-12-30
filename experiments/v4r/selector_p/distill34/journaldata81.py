"""Paper figures. Count the actual L2 episodes, including unsuccessful ones."""
import numpy as np
from maps79 import *
from collections import Counter
PAPER=WORK.parent/'中文论文图_20261230'
KEYS=('fixed38','morph17','morph03')
ED=np.arange(2075,2401,12.5)
EV=np.arange(1175,1801,25.)
XD=(ED[:-1]+ED[1:])*.5
YV=(EV[:-1]+EV[1:])*.5
N=(len(YV),len(XD))
def grid(a,b,m):
    return np.bincount(a+len(XD)*b,weights=np.asarray(m,float),minlength=np.prod(N)).reshape(N)
def build():
    PAPER.mkdir(exist_ok=True)
    ref=read(OUT/'sources.json')
    detail={};net={};summ={}
    for tag in KEYS:
        panel,mat,meta=source(tag)
        check(meta==ref['maps'][tag],'historical digest')
        p=STUDIES[tag][0]/'cases.csv'
        rows=sorted(readt(p),key=lambda r:int(r['seed']))
        def col(k):return np.array([float(r[k])for r in rows])
        d,v=col('target_range_km'),col('target_speed_mps')
        i=np.searchsorted(ED,d,side='right')-1;j=np.searchsorted(EV,v,side='right')-1
        dd,dv=col('dD_km'),col('dV_mps')
        sw=col('n_switches')
        ended=np.array([r['failure_category'] in ('COMPLETED_HIT','COMPLETED_MISS')for r in rows])
        hit=np.array([r['hit']=='True'for r in rows])
        check(np.isfinite(dd[ended]).all()and np.isfinite(dv[ended]).all(),'invalid endpoint')
        check(np.max(abs(dd[ended]+d[ended]-col('range_km')[ended]))<1e-6 and
              np.max(abs(dv[ended]+v[ended]-col('V_end')[ended]))<1e-6,'sign')
        DOK=ended & (abs(dd)<=5.)
        VOK=ended & (abs(dv)<=25.)
        check(np.all(hit==(DOK&VOK)) and np.all(grid(i,j,hit)==np.array(
             [[mat[(x-9,y-6)]for x in range(26)]for y in range(25)])),'grid mismatch')
        detail[tag]=(col('seed'),i,j,d,v,hit)
        variables=dict(hit=hit,D=DOK,V=VOK,short=ended&(dd< -5),long=ended&(dd>5),
            fast=ended&(dv>25),slow=ended&(dv< -25),Donly=VOK&~DOK,Vonly=DOK&~VOK,
            both=ended&~DOK&~VOK,aborted=~ended,n_switch=sw)
        check(np.all(sum(variables[s].astype(int)for s in ('hit','Donly','Vonly','both','aborted'))==1),'partition')
        for field,mask in variables.items():net[tag+'_'+field]=grid(i,j,mask)
        summ[tag]={field:int(mask.sum())for field,mask in variables.items()}
        summ[tag].update(end=int(ended.sum()),seed_model=meta['policy'],records=meta['files']['cases.csv'])
        print(tag,summ[tag]['end'],summ[tag]['hit'])
    a,b,c=detail.values()
    check(all(np.array_equal(x,y)for x,y in zip(a[:-1],c[:-1]))and not np.intersect1d(a[0],b[0]).size,'pairs')
    for t in ('00','01','10','11'):
        net['pair_'+t]=grid(a[1],a[2],(a[-1]==int(t[0])) & (c[-1]==int(t[1])))
        check(net['pair_'+t].sum()==ref['matched_R38_R03'][t],'pair sum')
    check(np.array_equal(net['pair_01']-net['pair_10'],net['morph03_hit']-net['fixed38_hit']),'delta')
    table(PAPER/'grid650.csv',[dict(D_lo_km=d,D_hi_km=d+12.5,V_lo_mps=v,V_hi_mps=v+25,n=100,
           **{k:int(M[y,x])for k,M in net.items()})for y,v in enumerate(EV[:-1])for x,d in enumerate(ED[:-1])])
    save(PAPER/'counts.json',dict(studies=summ,paired=ref['matched_R38_R03'],grid_sha256=sha((PAPER/'grid650.csv').read_bytes())))
def read_data():
    check(read(PAPER/'counts.json')['grid_sha256']==sha((PAPER/'grid650.csv').read_bytes()),'grid hash')
    v=readt(PAPER/'grid650.csv')
    return {k:np.array([int(r[k]) for r in v]).reshape(N)for k in list(v[0])[5:]}
if __name__=='__main__':build()
