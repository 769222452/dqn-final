"""A strong no-return-score alternative. Commit to one late feedback program."""
from bench import check
import schedule39, bank37

def actor(m):
    check(m['tick']==19 and m['arm']=='soft','registered clock')
    p=m['priority']
    check(not p['early'] and max(map(int,p['schedule']))==17,'priority')
    prior=schedule39.actor(p)
    bank=bank37.program_table(p['spec'])
    check(bank37.clock(p['spec'])['soft']==19,'clock drift')
    def apply(hist,point):
        y,key=prior(hist,point)
        if key is not None or point.tick!=19 or any(a is not None for _,_,a in hist):
            return y,key
        check(tuple(y)==point.student and bank37.enabled('soft',point),'eligibility')
        return bank['soft'](hist,point)
    return apply
