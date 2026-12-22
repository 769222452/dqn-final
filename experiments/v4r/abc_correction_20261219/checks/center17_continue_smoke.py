"""Exercise real student collection and aggregation on a disjoint local smoke cohort."""
from pathlib import Path
import sys
import center17_gen5 as g
from center17_gen5 import c
if __name__=='__main__':
    parent,root=map(lambda x:Path(x).resolve(),sys.argv[1:])
    cards=c.cohort(True)
    meta,orig,models,_=g.contract(parent,c.identity(cards,6,True),cards,True)
    train=cards["fit"]+cards["hold"]
    pilot=cards["fit"][:2]+cards["hold"][:1]
    q=c.build_stage(root,meta,'round_01',pilot,models)
    assert q==c.build_stage(root,meta,'round_01',pilot,models,True)
    for a in c.ARMS:
        z=g.Visits(train,a)
        z.collect(parent,orig,0,None)
        z.cases=pilot
        z.collect(root,meta,1,models[a])
        m=z.fit(root,meta,2,False)
        assert z.fit(root,meta,2,True)==m
        assert len(m['fit_identity']['plan_data'])==2 and m['holdout_scenarios']==models[a]['holdout_scenarios']
        print('SMOKE VERIFIED',a,m['fit_identity']['weighting']['new_fit_labels'],m['fit_counts'],flush=True)
