"""Frozen drag-request ablation. A real-valued request still selects a discrete geometry."""
from math import isfinite
LEVELS=[0.,.2,.4,.6,.8,1.]
ARMS={'A':('six',0.),'B005':('six',.005),'B010':('six',.01),'B020':('six',.02),
      'C':('direct',0.),'D':('direct',.01),'H':('hybrid',0.),'K':('hybrid',.01)}
def request(mode,w,legacy):
    if mode not in {'six','direct','hybrid'} or not isfinite(w) or not 0<=w<=1 or legacy not in LEVELS:
        raise ValueError('invalid command')
    if mode=='six':return legacy
    if mode=='hybrid'and legacy==0.:return 0.
    return w
def check(ok,msg):
    if not ok:raise ValueError(msg)
def nearest(levels,w):
    dist=[abs(x-w)for x in levels]
    return next(i for i,d in enumerate(dist)if d<=min(dist)+1.e-12)
def check_map(d,mode,cfg):
    """Independently reconstruct the plan components, shadow action and actual request."""
    levels=cfg['morph_levels'];dl=cfg['cl_levels'];lo,hi=cfg['cl_clip']
    ex=d['execution'];plans=d['plans'];seq=d['requests']
    check(levels==LEVELS and len(plans)==(len(ex)+15)//16 and len(seq)==(len(ex)+3)//4,'action counts')
    for j,q in enumerate(seq):
        t=12*j;u=plans[j//4][1];w=u[3+(t>=400)+(t>=800)]
        iw=nearest(levels,w);z=levels[iw]
        expected={'six':z,'hybrid':0. if iw==0 else w,'direct':w}[mode]
        cap=q['capped'];a=q['action'];x=ex[4*j]['cl_target']
        check(q['t']==t and q['cycle']==j//4+1 and q['morph']is True and u==q['retained']
              and len(cap)==6 and all(map(isfinite,cap))and cap[3:]==u[3:]and min(cap[:3])>0
              and cap[:3]==[min(r,max(cap[:3]))for r in u[:3]],'phase or pressure drift')
        check(type(a)is int and 0<=a<len(dl)*6 and a%6==iw and q['delta_cl']==dl[a//6]
              and isfinite(q['continuous_cl']) and q['continuous_w']==w and 0.<=w<=1.
              and q['requested_w']==expected and lo<=x<=hi,'discrete lift or real drag drift')
        if mode!='six':check(q['shadow_w']==z and q['mapping']==mode,'metadata')
        if j:
            prev=ex[4*j-1]['cl_target']
            check(a//6==nearest(dl,q['continuous_cl']-prev) and x==min(hi,max(lo,prev+q['delta_cl'])),'lift update')
        check(all(e['requested_w']==expected and e['cl_target']==x for e in ex[4*j:4*j+4]),'execution mismatch')
        for n in range(4*j,min(4*j+4,len(ex))):check(d['steps'][n][7]==expected,'sensor evidence')
