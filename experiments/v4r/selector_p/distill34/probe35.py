"""Only for the learning pool. Cover the previously absent high braking level at multiple pressures."""
from bench import *
import population, sweep35

SOURCES=('response34',)
PULSES={'low_q':(16,.42),'high_q':(16,.88),'later':(20,None)}
def clock(k):
    return PULSES[k][0]
def program(k,unused):
    start,r=PULSES[k]
    def act(hist,p):
        if not start<=p.tick<start+4:return p.student,None
        a=list(p.student)
        a[5]=p.upper[5]
        if r is not None:a[2]=max(p.lower[2],min(p.upper[2],r))
        return a,k
    return act

def subset():
    source=population.cases('historical')
    uid,records=verified('historical',True)
    bands=[[]for _ in range(4)]
    for x in source:
        r=records[x['seed']+'_I']
        u=unpack(uid,r['key'],r['sha'])
        o=u['decisions'][16]['obs']
        req=500*o[5]/432
        bands[int(np.searchsorted([.70,.95,1.15],req))].append(x)
    rng=np.random.default_rng(35122026)
    for b in bands:rng.shuffle(b)
    out=[]
    while len(out)<48:
        for b in bands:
            if b and len(out)<48:out.append(b.pop())
    check(len(out)==len({r['seed']for r in out})==48,'coverage subset')
    return out

if __name__=='__main__':
    rows=subset()
    sweep35.run('probe35','historical',rows,'probe35',{r['seed']:list(PULSES) for r in rows})
