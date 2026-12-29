"""A fixed menu of bounded high-level residuals for training the return gate.
No online teacher. The regression estimates a short-horizon response, never the final reward.
"""
from bench import check,np,read,verified,D,sha
from response35 import vec
from response34 import variables,level,LEVELS
import options34

SOURCES=('student34','response34','options34','response35')
START={'sustain':17,'trim':17,'pace':16,'late_trim':21,'release':15,'soft':19,'earlier':13,'joint':17}
DEFAULT=('sustain','trim','pace','late_trim','release','soft','earlier','joint')
def clock(k):
    return START[k]

def material():
    m=read(D/'fit35/response.json')
    previous=read(D/'runs/pilot/plan.json')['aux']
    check(m['version']==sha((D/'response35.py').read_bytes()),'estimator version')
    check(m['sources']=={k:verified(k)[0]for k in ('pilot','probe35')},'regression source')
    return dict(forecast=m,initial=previous)

def clamp(x,a,b):
    return min(b,max(a,x))
def band(p,i,x):
    return clamp(float(x),p.lower[i],p.upper[i])

def remaining(o,bias=0.):
    k,a,t=variables(o)
    return k+t*bias/2000.,a-bias/t,t

def current_demand(o,mode):
    k,a,t=remaining(o)
    # Shift the internal target slightly towards recovering range when necessary.
    bias=(-10.*np.tanh(k/5.)) if mode in ('pace','sustain') else 0.
    if mode in ('earlier','release'):bias=6.
    residual,mean,_=remaining(o,bias)
    gain=4.0 if mode=='soft' else 5.1
    desired=mean+gain*1000.*residual/(t*(t+42.))
    if t<=48.1:desired=mean
    return float(desired),mean,t,residual

def command(hist,p,mode,beta):
    o=p.obs
    base=p.student
    i=p.tick
    a=list(base)
    if i<17:
        if mode=='release':
            a[1]=band(p,1,.68)
            a[4]=band(p,4,0.)
            a[2]=band(p,2,.68)
            a[5]=band(p,5,0.)
        elif mode=='earlier':
            a[4]=band(p,4,0.)
            a[5]=band(p,5,0.)
        elif mode=='pace':
            k,mean,t=variables(o)
            prev=hist[-1][0].obs
            recent=800.*(prev[1]-o[1])/48.
            predicted=k+.5*(mean-recent)*t*36./1000.
            a[2]=band(p,2,.80)
            if predicted< -2.:a[5]=band(p,5,.20)
            elif predicted>3.:a[5]=band(p,5,.8)
        return a
    desired,mean,t,residual=current_demand(o,mode)
    rho=1.+.1*o[6]
    q=.9+.1*o[7]
    if mode in ('sustain','pace'):
        ref=.805
    elif mode=='release':
        ref=.67 if i<22 else .95
    elif mode=='earlier':
        ref=.86 if i<21 else .95
    else:
        ref=base[2]
    ref=band(p,2,ref)
    rs=[ref]
    if mode in ('trim','late_trim'):
        rs.extend([band(p,2,r) for r in (ref-.14,ref+.14)])
    actions=[]
    for r in dict.fromkeys(rs):
        # Model all six requests before selecting among the physically available commands.
        estimates=np.stack([vec(o,r,w)for w in LEVELS])@beta
        # Convert an energy change back to a speed-change estimate by assuming
        # the pressure settles near the command. The conversion only shapes a proposal.
        v=2400.+800.*o[1]
        goal=min(r,.95*rho)
        hdrop=clamp(6250.*np.log(max(.15,goal)/max(.15,q))+12500.*(v-1000*o[12])/v,-3200.,6200.)
        pressure_term=9.8*hdrop/(max(1250.,v)*t)
        continuation=estimates[:,1]-pressure_term
        maximum=float(max(continuation.max(),estimates[:,0].max()))-.045
        minimum=float(min(continuation.min(),estimates[:,0].min()))+.02
        if maximum<minimum:maximum=minimum
        need=clamp(desired,mean+(mean-maximum)*(t-48.)/48.,mean+(mean-minimum)*(t-48.)/48.)
        choices={}
        for b in [base[5],p.lower[5],p.upper[5],*LEVELS]:
            w=band(p,5,b)
            j=level(w)
            wref=LEVELS[j]
            # Centering a command in its tier preserves the ability to request the adjacent tier.
            target=band(p,5,wref)
            if level(target)==j and mode not in ('soft','late_trim'):w=target
            choices.setdefault(j,w)
        for j,w in choices.items():
            weight=min(.44,max(0.,(t-90.)/650.))
            estimate=(1.-weight)*estimates[j,0]+weight*continuation[j]
            inertia=.012 if mode!='soft' else .046
            cost=abs(need-estimate)+inertia*abs(j-level(base[5]))+.12*abs(r-ref)
            # When the estimated high-drag end has insufficient coverage, avoid
            # interpreting a tiny fitted rank reversal as decisive saturation evidence.
            if need>maximum+.05 and j<max(choices):cost+=.05*(max(choices)-j)
            if need<minimum-.05 and j>min(choices):cost+=.05*(j-min(choices))
            actions.append((float(cost),r,w))
    _,a[2],a[5]=min(actions,key=lambda v:v[0])
    return a

def program(key,model):
    if key=='joint':return options34.fixed('joint',model['initial'])
    start=clock(key)
    beta=np.asarray(model['forecast']['beta'])
    def run(hist,p):
        if p.tick<start:return p.student,None
        return command(hist,p,key,beta),key
    return run
