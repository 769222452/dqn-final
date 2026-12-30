"""Late supplemental decisions. The controls have no access to future paths."""
from bench import check
import schedule39, bridge39

def combine(priority,extra,start):
    check(type(start) is int and start in (16,18),'predefined starting tick')
    def act(hist,p):
        # Once a program was selected, its own feedback must keep operating.
        # Both closures share the same bank. The priority policy knows the
        # bank's continuation for every possible supplement, including noops.
        y,a=priority(hist,p)
        if any(event is not None for _,_,event in hist):
            check(a is None or a==next(e for _,_,e in hist if e is not None),'continuation')
            return y,a
        if a is not None or p.tick<start:
            return y,a
        check(tuple(y)==p.student,'silent deviation')
        return extra(hist,p)
    return act

def actor(m):
    p=m['priority']
    control=m['extra']
    check(not p['early'] and p['spec']==control['spec'],'bank mismatch')
    check(max(map(int,p['schedule']))==17 and control['scope']=='wide','schedule')
    check(control['algorithm'] in ('rule','increment'),'supplement')
    # defer39 delays/reconsiders only at ticks 12 and 13. After 16, its
    # decision in an uncommitted history is exactly this bridge selector.
    return combine(schedule39.actor(p),bridge39.actor(control),m['start'])
