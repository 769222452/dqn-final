"""Selective, causal intervention in the prefix of J.
The training table has a fresh outcome for every option. A deferred option is
a competitor only. If we wait we use the actual observation at the next tick.
"""
from bench import check,np
from response34 import variables
from pulse76 import pulse,HISTORY_PREFIX,WINDOW
from math import isfinite
import terminal77
SLOTS=(2,3,5,7)
ARMS=('p2_ease','p3_ease','p5_ease','p7_ease','p3_up','p3_down')
WHEN=tuple(int(a[1]) for a in ARMS)
METHODS=('none','greedy','selective','defer','reserve','only144')

def feature(h,p):
    # Use kinematics, the onboard drag estimate, pressure policy and recent
    # measured response. The simulator / task id / outcome never enter here.
    i=p.tick
    check(i in SLOTS and len(h)==i and h[-1][0].tick==i-1,'feature clock')
    o=p.obs
    k,a,t=variables(o)
    previous=h[-1][0].obs
    old=h[-2][0].obs
    speed=2400.+800.*o[1]
    height=40000.+10000.*o[0]
    vdrop=800.*(previous[1]-o[1])/48.
    avg=800.*(old[1]-o[1])/96.
    dh=10000.*(previous[0]-o[0])
    energy=vdrop+9.81*dh/(48.*max(1000.,speed))
    # Two target moments, their curvature correction and a required mean
    # speed change relative to the remaining end speed.
    roll=(a-.68)*t/100.-k*10./t
    early=a+2000.*k/(t*t)
    late=a-2000.*k/(t*t)
    q=.9+.1*o[7]
    r=p.student[0];w=p.student[3]
    prev=h[-1][1]
    est=o[23]
    d,qv=variables(previous)[:2]
    z=[k/55.,(a-.73)/.11,(late-.65)/.14,(early-.79)/.17,roll/1.45,
       (1000*o[12]-1450.)/115.,(speed-2150.)/190.,
       (r-.75)/.16,(w-.2)/.32,(q-.7)/.27,(height-28500)/7500.,
       (vdrop-.8)/.65,(energy-.8)/.5,(avg-.8)/.46,(k-d)/24.,(qv-a)/.06,
       (r-prev[0])/.1,(w-prev[3])/.17,o[9]*.64,est*8.,o[8]*.5,o[6]*.33,
       o[2]*2.,o[13]*.5,o[14]*.35]
    check(len(o)==30 and all(map(isfinite,z)),'nonfinite features')
    return np.clip(np.asarray(z,float),-4.,4.)

def squared(x,z):
    return np.maximum(np.sum(x*x,axis=1)[:,None]+np.sum(z*z,axis=1)[None,:]-2*(x@z.T),0.)

def kernel(x,z):
    # A smooth mission scale plus a local state scale; no tile coordinates.
    c=squared(x[:,:7],z[:,:7])
    d=squared(x,z)
    return .5*np.exp(-c/4.)+.5*np.exp(-d/10.)

def fit(x,measures):
    n=len(x);check(n==len(measures) and n>=30,'insufficient fit tasks')
    k=kernel(x,x)
    target=np.asarray(measures,float)
    check(target.shape==(n,len(ARMS),6) and np.isfinite(target).all(),'outcome array')
    # [return gain, win, loss, unsafe, positive margin, reference failure].
    # Fit a joint regression using actual gains, including unchanged commands.
    y=target[:,:,:3].reshape(n,-1)
    alpha=np.linalg.solve(k+.35*np.eye(n),y)
    return dict(x=x,weights=alpha,wins=target[:,:,1],losses=target[:,:,2],
        gain=target[:,:,0],ok=(target[:,:,3].sum(0)==0).astype(float),
        misses=target[:,0,-1],floor=target[:,:,4])

def estimate(head,x):
    a=head['x']
    check(len(a)==len(head['weights']),'malformed head')
    w=kernel(x,a)
    est=(w@head['weights']).reshape(len(x),len(ARMS),3)
    # Effective support, proximity to previous harms and strength of positive
    # evidence. The nonnegative smoother is distinct from signed kernel ridge.
    z=w**3
    total=np.maximum(z.sum(1,keepdims=True),1e-12)
    mass=z/total
    count=1./np.maximum((mass*mass).sum(1),1e-12)
    win=mass@head['wins']
    loss=mass@head['losses']
    avg=mass@head['gain']
    risk=(mass@head['misses'])[:,None]
    strength=np.maximum(z@head['wins'],0.)
    energy=mass@head['floor']
    return dict(r=est[:,:,0],pos=est[:,:,1],neg=est[:,:,2],wins=win,loss=loss,
        delta=avg,miss=risk,cred=count[:,None],strength=strength,margin=energy,ok=head['ok'][None,:]>0.)

def ranking(q,mode):
    check(mode in METHODS,'routing recipe')
    # All online decisions retain J by default. Global quarantine of options
    # with any observed new safety failure does not imply safety on new tasks.
    value=q['r']+.5*q['pos']-1.5*np.maximum(q['neg'],0.)
    support=q['ok'] & (q['cred']>=5.) & (q['r']>0.)
    if mode=='greedy':
        return np.where(support & (value>.08),value,-np.inf)
    good=(support & (q['pos']>.025) & (q['wins']>=2.*q['loss']) &
          (q['strength']>=.10) & (q['delta']>0.) & (q['miss']>=.15))
    if mode=='reserve':good&=(q['wins']>=4.*q['loss']) & (q['miss']>=.5) & (q['margin']>=0.)
    score=value+.30*q['delta']-q['loss']
    return np.where(good & (score>.10),score,-np.inf)

def choose(q,i,mode):
    check(i in SLOTS,'tick')
    if mode=='none' or (mode=='only144' and i!=3):return [None]*len(q['r'])
    val=ranking(q,mode)
    if mode in ('defer','reserve'):allowed=np.array(WHEN)>=i
    else:allowed=np.array(WHEN)==i
    ans=[]
    for r in val:
        j=int(np.argmax(np.where(allowed,r,-np.inf)))
        ans.append(ARMS[j]if np.isfinite(r[j]) and WHEN[j]==i else None)
    return ans

def load_heads(model):
    check(set(model)=={str(i) for i in SLOTS},'clock coverage')
    return {int(i):{k:np.asarray(v,float)for k,v in b.items()}for i,b in model.items()}

def router(heads,method):
    check(method in METHODS and method!='none','no active router')
    def decide(h,p):
        tag=next((t for _,_,t in h if t and t.startswith(HISTORY_PREFIX)),None)
        if tag:
            arm=tag[len(HISTORY_PREFIX):]
            check(arm in ARMS,'unrecognized pulse history')
            if p.tick>=int(arm[1])+WINDOW:return None
        else:
            if p.tick not in SLOTS:return None
            state=feature(h,p)[None,:]
            arm=choose(estimate(heads[p.tick],state),p.tick,method)[0]
            if not arm:return None
            tag=HISTORY_PREFIX+arm
        return pulse(p,arm.split('_')[1]),tag
    return decide
