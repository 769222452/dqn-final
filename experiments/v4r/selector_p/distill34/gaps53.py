"""A complete list of development disagreements, not a proposed dispatch rule."""
from bench import *
import evaluate34 as ev, student34 as sim, population

def changed(u,v):
    # Compare both controls, not only the update time relative to the incumbent.
    h=sim.first_change(u,v)
    a,b=(z['data']['execution'] for z in (u,v))
    check(len(a)==len(b)==400 and row(u)['hit']!=row(v)['hit'],'wrong example definition')
    start,act,hour=h['plan_s'],h['execute_s'],h['physical_s']
    check(hour is not None and start is not None and start<=hour,'causality')
    def different(keys):
        return [i*3 for i,(r,s) in enumerate(zip(a,b,strict=True))if any(r[k]!=s[k]for k in keys)]
    shapes=different(('target','source'))
    certified=different(('committed','certified_index'))
    request=different(('requested_w',))
    return dict(plan=start,execution=act,state=hour,shape=shapes[0] if shapes else None,
                cl_index=certified[0] if certified else None,drag_level=request[0] if request else None,
                unequal_shapes=len(shapes),unequal_certificates=len(certified),unequal_drag=len(request))

def get(g):
    check(g in population.DEVELOP,'development only')
    arrays=[]
    for name in ('physical','hold460'):
        k=ev.eval_name(name,g)
        uid,r=verified(k)
        m=ev.artifact(name)
        check(read(D/'runs'/k/'plan.json')['frozen_id']==digest(m),'candidate')
        arrays.append((uid,r,digest(m)))
    src,ref=verified(g)
    results=[]
    for x in population.cases(g):
        s=x['seed'];key=s+'_J'
        if arrays[0][1][key]['hit']==arrays[1][1][key]['hit']:continue
        obj=[]
        for uid,r,did in arrays:
            y=unpack(uid,key,r[key]['sha'])
            check(y['frozen_id']==did and y['restart_s']==0 and not y['labels'] and
                  all(r[key][q]==v for q,v in row(y).items()),'wrong flight')
            obj.append(y)
        u,v=obj
        incumbent=unpack(src,s+'_I',ref[s+'_I']['sha'])
        aa,bb=[sim.first_change(incumbent,y)for y in obj]
        def arm(y):return y['events34'][0]['method']if y['events34'] else 'I'
        z=dict(group=g,seed=s,tile=x['tile'],range_km=x['target_range_km'],speed=x['target_speed_mps'],
               I=ref[s+'_I']['hit'],T=ref[s+'_T']['hit'],rule_arm=arm(u),learned_arm=arm(v),
               rule_from_I=aa['plan_s'],learned_from_I=bb['plan_s'],**changed(u,v))
        for tag,y in [('rule',u),('learned',v)]:
            z.update({tag+'_'+k:w for k,w in row(y).items()})
        results.append(z)
    return sorted(results,key=lambda r:(r['plan'],r['seed']))

if __name__=='__main__':
    z=get('development')+get('focus_dev')
    table(D/'reports/disagreement53.csv',z)
    for r in z:print(*(r[k]for k in ('seed','rule_arm','learned_arm','plan','execution','state','shape','cl_index','drag_level',
                                   'unequal_shapes','unequal_certificates','unequal_drag')))
