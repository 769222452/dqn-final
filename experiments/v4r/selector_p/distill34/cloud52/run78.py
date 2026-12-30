"""Deployment checks run on the original P76 zero-start scheduler.

Installation happens on import in each spawned child. This changes only the high
level actor builder. Baselines, authentication of the platform, and evidence
logging remain with the pinned P52 and P76 code. No scenario is passed to a policy.
"""
from functools import lru_cache
import run76 as r
import deploy78

@lru_cache(1)
def setting():
    s=r.exp()
    recipes=s['recipes']
    r.check(set(recipes)==set(s['arms'])-{'I','T','J'} and 'J' in s['arms'],'deployment arms')
    r.check(set(s.get('trace',[]))<=set(s['arms'])-{'I','T'},'trace roles')
    return s

@lru_cache(None)
def choose(arm):
    s=setting()
    _,b,j=r.inputs()
    m=r.pulse76.verify_parent(b)
    if arm=='J':return j
    r.check(arm in s['recipes'],'unknown role')
    rec=s['recipes'][arm]
    if rec['version']==78:
        return deploy78.actor(j,m,rec['config'],s.get('router_sha'))
    if rec['version']==79:
        import deploy79
        return deploy79.actor(j,m,rec['config'])
    if rec['version']==80:
        import first80
        return first80.actor(j,m,rec['config'])
    if rec['version']==81:
        import select81
        return select81.actor(j,m,rec['config'])
    if rec['version']==83:
        import reserve83
        return reserve83.actor(j,m,rec['config'])
    raise ValueError('unknown frozen version')

r.actor76=choose
if __name__=='__main__':r.study()
