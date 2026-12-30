"""Two historical versions only. One-to-one grid matching and optional matching of target coordinates."""
from maps79 import STUDIES,WORK,source,readt,table,save,sha,check
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import fisher_exact
from functools import lru_cache
from pathlib import Path
import os,sys
DEST=WORK.parent/'中文汇报图_固定R38_变构R17'
OUT=DEST/'数据'
TAGS=('fixed38','morph17')
DX=np.arange(2075.,2400.1,12.5)
DY=np.arange(1175.,1800.1,25.)
SE=np.arange(1937.5,2475.1,12.5)
VE=np.arange(1025.,1750.1,25.)
@lru_cache(None)
def p_exact(a,b):
    return float(fisher_exact([[a,100-a],[b,100-b]],alternative='two-sided').pvalue)
def holm(p):
    p=np.asarray(p)
    idx=np.argsort(p,kind='stable')
    q=np.empty_like(p)
    q[idx]=np.minimum(1.,np.maximum.accumulate(np.arange(len(p),0,-1)*p[idx]))
    check(np.all(q>=p),'adjusted p')
    return q
def loadset(key):
    panel,grid,meta=source(key)
    st=readt(STUDIES[key][0]/'cases.csv')
    tiles=defaultdict(list)
    for r in st:
        s=r['seed']
        x,y,h=panel[s]
        i=int((x-DX[0])//12.5);j=int((y-DY[0])//25.)
        tiles[i,j].append((int(s),x,y,h))
    rows=sorted(st,key=lambda r:int(r['seed']))
    def col(k):return np.array([float(r[k])for r in rows])
    d,v=col('target_range_km'),col('target_speed_mps')
    i=((d-DX[0])//12.5).astype(int);j=((v-DY[0])//25.).astype(int)
    finish=np.array([r['failure_category'] in ('COMPLETED_HIT','COMPLETED_MISS')for r in rows])
    hit=np.array([r['hit']=='True'for r in rows])
    s1,v1=col('range_km'),col('V_end')
    dd,dv=col('dD_km'),col('dV_mps');sw=col('n_switches')
    check(np.isfinite(sw).all()and np.all(sw>=0)and np.all(sw==sw.astype(int)),'switches')
    check(np.allclose(dd[finish],(s1-d)[finish],atol=1e-6,rtol=0) and
          np.allclose(dv[finish],(v1-v)[finish],atol=1e-6,rtol=0),'error orientation')
    dok=finish&(abs(dd)<=5);vok=finish&(abs(dv)<=25)
    check(np.array_equal(hit,dok&vok),'flag')
    flags=dict(hit=hit,short=finish&(dd< -5),long=finish&(dd>5),fast=finish&(dv>25),slow=finish&(dv< -25),
         Donly=vok&~dok,Vonly=dok&~vok,both=finish&~dok&~vok,aborted=~finish,n_switch=sw)
    check(np.all(sum(flags[k].astype(int)for k in ('hit','Donly','Vonly','both','aborted'))==1),'not exhaustive')
    data={k:np.bincount(j*26+i,weights=a,minlength=650).reshape(25,26).astype(int)for k,a in flags.items()}
    check(all(grid[i-9,j-6]==data['hit'][j,i] and len(tiles[i,j])==100 for i,j in tiles),'grid')
    end=np.histogram2d(s1[finish],v1[finish],bins=(SE,VE))[0].T.astype(int)
    check(end.sum()==finish.sum(),'terminal records lost')
    ecdf={}
    for k,z,step in [('range',dd,1.),('speed',dv,2.5)]:
        zz=np.sort(np.abs(z[finish]))
        ecdf[k]=[int(np.searchsorted(zz,t,side='right'))for t in np.arange(0.,401*step,step)]
        check(ecdf[k][-1]==finish.sum(),'cdf support')
    n_sw=np.bincount(sw[finish].astype(int),minlength=90)
    ok_sw=np.bincount(sw[hit].astype(int),minlength=90)
    check(len(n_sw)==len(ok_sw)==90,'switch histogram support')
    return dict(targets=tiles,seed=set(panel),coords=set(z[:2]for z in panel.values()),info=dict(round=meta['round'],
       hits=meta['hits'],n=meta['total'],normal_endpoints=int(finish.sum()),sha=meta['files']['cases.csv'],
       model=meta['policy'],abs_D_median=float(np.median(abs(dd[finish]))),abs_V_median=float(np.median(abs(dv[finish]))),
       switches=sw[finish].mean(),sw_median=float(np.median(sw[finish]))),
       data=data,end=end,ecdf=ecdf,sw=n_sw,sw_hit=ok_sw)
def build():
    OUT.mkdir(exist_ok=True,parents=True)
    a,b=me=[loadset(k)for k in TAGS]
    check(not a['seed']&b['seed'] and set(a['targets'])==set(b['targets']) and len(a['targets'])==650,'scope')
    g=[];gaps=[];stats_match=[]
    for j,v in enumerate(DY[:-1]):
        for i,x in enumerate(DX[:-1]):
            common=dict(D_lo_km=x,D_hi_km=x+12.5,V_lo_mps=v,V_hi_mps=v+25,n_each=100)
            p,q=[np.asarray(sorted(r['targets'][i,j]))[:,1:3]for r in me]
            # No outcome column enters this auxiliary target-matching exercise.
            norm=np.hypot((p[:,None,0]-q[None,:,0])/5.,(p[:,None,1]-q[None,:,1])/25.)
            left,right=linear_sum_assignment(norm)
            check(len(set(left))==len(set(right))==100,'without replacement')
            gap=np.abs(p[left]-q[right]);gaps.extend(gap.tolist())
            stats_match.append(dict(**common,avg_abs_D_km=gap[:,0].mean(),avg_abs_V_mps=gap[:,1].mean(),
                p95_abs_D_km=np.quantile(gap[:,0],.95),p95_abs_V_mps=np.quantile(gap[:,1],.95)))
            u,w=[int(r['data']['hit'][j,i])for r in me]
            g.append(dict(**common,**{tag+'_'+k:int(mat[j,i])for tag,o in zip(TAGS,me)for k,mat in o['data'].items()},
                 diff_pp=w-u,Fisher_p=p_exact(u,w)))
    adj=holm([r['Fisher_p']for r in g])
    for u,r in zip(adj,g):r['Holm_p']=float(u)
    delta=np.array([r['diff_pp']for r in g])
    print('Holm',int((adj<.05).sum()),'range',delta.min(),delta.max(),'equal',int((delta==0).sum()))
    print('check',len(a['coords']&b['coords']),np.mean(gaps,axis=0),np.quantile(gaps,.95,axis=0))
    table(OUT/'grids.csv',g)
    table(OUT/'matching.csv',stats_match)
    table(OUT/'endpoints.csv',[dict(D_lo_km=d,V_lo_mps=v,**{t:int(r['end'][j,i])for t,r in zip(TAGS,me)})
        for j,v in enumerate(VE[:-1])for i,d in enumerate(SE[:-1])])
    table(OUT/'errors.csv',[dict(D_tol_km=t,V_tol_mps=t*2.5,
         **{tag+'_'+z:obj['ecdf'][z][t]for tag,obj in zip(TAGS,me) for z in ('range','speed')})for t in range(401)])
    table(OUT/'switches.csv',[dict(n_switch=k,complete=int(b['sw'][k]),hits=int(b['sw_hit'][k]))for k in range(90)])
    info={k:z['info']for k,z in zip(TAGS,me)}
    info.update(n_cells=650,n_each=100,same_l2_seed_count=0,same_target_count=len(a['coords']&b['coords']),
        mean_abs_delta=np.mean(gaps,axis=0).tolist(),p95_abs_delta=np.quantile(gaps,.95,axis=0).tolist(),
        grid_difference=delta.mean(),higher=int((delta>0).sum()),equal=int((delta==0).sum()),lower=int((delta<0).sum()),
        positive_holm=int(((adj<.05)&(delta>0)).sum()),negative_holm=int(((adj<.05)&(delta<0)).sum()),
        files={p.name:sha(p.read_bytes())for p in OUT.glob('*.csv')if p.name in ('grids.csv','matching.csv','endpoints.csv','errors.csv','switches.csv')})
    save(OUT/'source.json',info)
if __name__=='__main__':build()
