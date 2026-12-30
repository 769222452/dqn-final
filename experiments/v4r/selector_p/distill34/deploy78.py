"""Composition of a frozen early router and independently switchable late checks."""
from bench import *
import feedback77,pulse76,router78,terminal77
from student34 import choice
from replay77 import make_point

GATES=('none','coast')
END=('off','two','box','buffer')
def config(router='none',gate='coast',late='box'):
    check(router in router78.METHODS and gate in GATES and late in END,'unknown module')
    return dict(router=router,gate=gate,late=late)
@lru_cache(2)
def weights(expected):
    path=D/'freeze/local78.json.gz'
    b=path.read_bytes()
    check(sha(b)==expected,'unverified early policy')
    spec=json.loads(gzip.decompress(b))
    check(spec['schema']=='early-decision/78' and spec['parent']==pulse76.FROZEN,'wrong epoch')
    for k in ('router78','pulse76','replay77'):
        check(spec['code'][k]==sha((D/(k+'.py')).read_bytes()),'changed router '+k)
    return router78.load_heads(spec['heads'])

def actor(j,m,cfg,fp=None):
    check(cfg==config(**cfg),'unexpected configuration')
    early=None
    if cfg['router']!='none':early=router78.router(weights(fp),cfg['router'])
    return feedback77.actor(j,m,late=cfg['late'],retain=cfg['gate']=='coast',early=early)

def replay(raw,ctrl,reference):
    # Only *identical* action histories can reuse a stored trajectory. A changed
    # event with unchanged actions (e.g. arming a delayed program) must also be
    # propagated inside the updated actor. Never reuse an old post-change state.
    saved=[];test=[];first=None
    for i,(o,a,b)in enumerate(raw):
        check(i==0 or o[24:]==raw[i-1][1],'wrong prev')
        p=make_point(i,o,b,a if i==0 else None)
        y,old=choice(reference,saved,p)
        check(y==tuple(a),'parent execution changed')
        u,new=choice(ctrl,test,p)
        if new!=old and first is None:first=i
        if u!=y:return dict(step=i,marker=first,role=old,new=new,original=y,action=u)
        saved.append((p,y,old));test.append((p,u,new))
    return dict(step=None,marker=first,role=None,new=None,original=None,action=None)

def data(u):
    return [[q['obs'],q['action'],q['base']]for q in u['decisions']]
