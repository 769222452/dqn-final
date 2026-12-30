"""Counterfactual high-level programs. Each keeps the opening and the frozen student backbone."""
from bench import check
from response34 import level,LEVELS,candidate

PROGRAMS={
    'ease':(17,'step',-1),
    'brake':(17,'step',1),
    'wait':(16,'step',-1),
    'late':(21,'acc',4.5),
    'balance':(17,'acc',4.5),
    'joint':(17,'joint',4.5),
    'guard':(19,'acc',3.5),
    'r60':(1,'cruise',.60),
    'r76':(1,'cruise',.76),
    'r92':(1,'cruise',.92),
    'mid':(9,'cruise',.70),
    'delay':(16,'delay',4.5)
}
DEFAULT=('ease','brake','late','balance','joint','guard','delay')
TEST_ONLY=('r60','r76','r92','mid')

def fixed(key,model):
    initial,kind,par=PROGRAMS[key]
    def act(history,p):
        i=p.tick
        if i<initial:return p.student,None
        a=list(p.student)
        if kind=='step':
            if i!=initial:return p.student,None
            j=level(a[5])
            a[5]=LEVELS[min(5,max(0,j+par))]
        elif kind in ('acc','joint'):
            a=candidate(history,p,model,par,kind=='joint')
        elif kind=='cruise':
            if i<=16:
                j=min(1,(48*i)//400)
                a[j]=par
                a[j+3]=0.
            else:
                a=candidate(history,p,model)
        elif kind=='delay':
            if i==16:a[5]=0.
            else:a=candidate(history,p,model)
        else:raise ValueError(key)
        return [float(min(h,max(l,w))) for w,l,h in zip(a,p.lower,p.upper)],key
    return act

def clocks(arms):
    check(len(arms)>0 and len(set(arms))==len(arms),'arm list')
    return {k:PROGRAMS[k][0] for k in arms}
