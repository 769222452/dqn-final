"""An auxiliary 48 s speed-change regressor. It is never the return or the evaluation simulator."""
from bench import *
import population

LEVELS=(0.,.2,.4,.6,.8,1.)
def level(w):
    return min(range(6),key=lambda i:abs(LEVELS[i]-w))

def variables(o):
    duration=1200.-1200.*o[3]
    v0=2400.+800.*o[1]
    vf=1000.*o[12]
    h=40000.+10000.*o[0]
    # Curvature adjustment is a feature, not a new equation of motion.
    length=1000.*o[4]
    k=(.5*(v0+vf)*duration/(1.+h/6371000.)/1000.-length)
    a=(v0-vf)/duration
    return k,a,duration

def response_inputs(o,r,w):
    rho=1.+o[6]*.1
    q=.9+o[7]*.1
    goal=min(r,.95*rho)
    d=(goal-q)*5.
    v=(2400.+800.*o[1]-1600.)/300.
    h=(40000.+10000.*o[0]-25000.)/4000.
    q=(q-.65)/.25
    g=o[2]*12.
    c=(o[16]-.6)*3.
    k=o[9]
    w0=o[15]
    z=level(w)
    # Common slopes plus tier-dependent offsets, speed and pressure slopes.
    base=[1.,v,h,g,q,c,d,np.tanh(4.*d),o[6],o[8],k,o[23]*5.,w,w0,w0-w,
          v*v,h*h,q*q,d*d,np.sign(d),q*d,g*d,c*d,q*c,c*v,c*c,q*g,
          w*v,w*g,w*h,w*q,w*d,w*c,w*k,w*w,w0*v,w0*q,w0*d,w0*c]
    return np.array(base+[float(j==z)*y for j in range(6) for y in (1.,v,q,g,d,w0,c)],float)

def step_pairs(u):
    d=u['data']
    for q in u['decisions']:
        i=q['index']
        if i<17 or len(d['steps'])<16*(i+1):continue
        end=d['steps'][16*i+15]
        if end[1]!=48*(i+1):continue
        o=q['obs'];a=q['action']
        v=2400.+800.*o[1]
        check(abs(v-d['steps'][16*i-1][3])<1.e-8,'obs decoding')
        actual=d['requests'][4*i]['requested_w']
        check(abs(actual-a[5])<=.1+1e-10 and all(x['requested_w']==actual for x in d['requests'][4*i:4*i+4]),'tier changes')
        yield response_inputs(o,a[2],actual),(v-end[3])/48.,i,actual

def train(x,y,reg=3.):
    n=x.shape[1]
    return np.linalg.solve(x.T@x+reg*np.eye(n),x.T@y)

def fit(names):
    rows=[];sources={}
    for k in names:
        check(k in population.LEARN,'forbidden fit source')
        uid,r=verified(k)
        sources[k]=uid
        for x in population.cases(k):
            z=r[x['seed']+'_I']
            u=unpack(uid,z['key'],z['sha'])
            for vec,y,i,tier in step_pairs(u):
                rows.append((vec,y,i,tier,x['tile']))
    X=np.stack([t[0] for t in rows]);y=np.array([t[1] for t in rows])
    tiles=np.array([t[-1] for t in rows]);arms=np.array([level(t[3]) for t in rows])
    folds=np.array([int(sha(t.encode())[:12],16)%5 for t in tiles])
    pred=np.zeros_like(y)
    for j in range(5):
        p=folds==j
        check(p.any() and (~p).any(),'folds')
        pred[p]=X[p]@train(X[~p],y[~p])
    err=pred-y
    def report(a):
        return dict(n=int(len(a)),mae=float(np.mean(abs(a))),p95=float(np.quantile(abs(a),.95)),
                    bias=float(a.mean()))
    return dict(sources=sources,sha=sha(Path(__file__).read_bytes()),beta=train(X,y).tolist(),
                cv_by_tile=report(err),per_level=[report(err[arms==j]) if np.any(arms==j) else None for j in range(6)])

def candidate(history,p,model,gain=4.5,adjust_r=False):
    check(p.tick>=17 and model['sha']==sha_self(),'terminal model')
    o=p.obs
    beta=np.asarray(model['beta'])
    k,a,t=variables(o)
    # Average speed feedback plus the residual between linear-speed range and requested range.
    desired=a+gain*1000.*k/(t*(t+55.))
    desired=np.clip(desired,.15,2.2)
    a0=p.student
    rw=[a0[2]]
    if adjust_r:
        rw.extend(max(p.lower[2],min(p.upper[2],a0[2]+offset)) for offset in (-.14,.14))
    w_levels=[a0[5]]+[max(p.lower[5],min(p.upper[5],w)) for w in LEVELS]
    records={}
    for r in rw:
        for w in w_levels:
            j=level(w)
            # Original memory wins on an identical request.
            if (r,j) in records:continue
            est=float(response_inputs(o,r,w)@beta)
            penalty=.024*abs(j-level(a0[5]))+.17*abs(r-a0[2])
            if model['per_level'][j] is None or model['per_level'][j]['n']<8:
                penalty+=.045
            records[(r,j)]=(abs(est-desired)+penalty,r,w)
    _,r,w=min(records.values(),key=lambda u:u[0])
    z=list(a0)
    z[2],z[5]=r,w
    return z

@lru_cache(None)
def sha_self():
    return sha(Path(__file__).read_bytes())
