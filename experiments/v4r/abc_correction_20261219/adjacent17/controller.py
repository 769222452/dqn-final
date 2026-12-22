"""Controller adapter for center17. Caller must request an unaccepted diagnostic explicitly."""
from .advantage import frozen
from .rollout import ca, check, neighbor, features, override, OUT, read, model

class AdjacentStudent(ca.Student):
    """Call .action(env) on the original 12 second clock. The scheduled plan remains in memory."""
    def __init__(self,env,*,diagnostic=False):
        super().__init__(env,model(15))
        digest,self.choose=frozen()
        self.selector_sha256=digest
        self.trigger=None
        self.enabled=diagnostic
        if not diagnostic:
            verdict=read(OUT/'decision.json')
            check(verdict["frozen"]==digest and verdict["unchanged_parent"]==self.policy["sha256"],
                  "Unrecognized admission decision")
            self.enabled=verdict['promote'] is True
        check(self.morph,"Only evaluated with morph permission")

    def action(self,env):
        a=int(super().action(env))
        if not self.enabled or self.trigger is not None:
            return a
        q=self.decision_log[-1]
        other=neighbor(env.t,q['continuous_w'],a)
        if other is None:
            return a
        x=features(env,self,q,other)
        decision=self.choose(x)
        self.trigger=dict(t=env.t,a=a,alt=other,x=x,raw_w=q['continuous_w'],decision=decision)
        if decision['apply']:
            override(self,other)
            return other
        return a
