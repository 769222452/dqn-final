"""Fresh independent development of the bidirectional trigger. No final outcomes."""
from history83 import *
from design76 import register,plan,fresh
import cohort77

def extra():
    hold=fresh(764830000,6)
    known=sum(cohort77.subjects().values(),[])
    check(len(hold)==816 and len(set(x['seed']for x in hold+known))==len(hold)+len(known),'repeat')
    check(len(set((x['target_range_km'],x['target_speed_mps'])for x in hold+known))==len(hold)+len(known),'target overlap')
    check(len(set(x['tile']for x in hold))==136 and all(i==6 for i in Counter(x['tile']for x in hold).values()),'tiles')
    return hold
def intent():
    check(read(AREA/'replay_seal.json')['code']==sha((D/'reserve83.py').read_bytes()),'actor drift')
    recs={'F':read(BOX/'recipes.json')['F'],'L':recipe()}
    return plan('refine',extra(),['J','F','L'],'Additional development only. No access to final outcomes.',
               recipes=recs,trace=['F','L'],rules=sha((D/'P83_RULE_ZH.md').read_bytes()),
               precedent=digest(read(AREA/'replay_seal.json')))
def secondary(z,out,k,l,c):
    base=roles({'F':z['recipes']['F']})['F']
    original=roles({'K':read(BOX/'recipes.json')['K']})['K']
    first=actor83(recipe('first'))
    current=actor83(recipe())
    rows=[]
    for s,d in out.items():
        ref=d[k];opt=d[l]
        check(not audit_obs(ref,base),'F cannot trigger')
        tag=audit_obs(opt,current)
        if not tag:check(opt['sequence']==ref['sequence'],'unexplained change')
        use=tag.startswith('p3_')
        only_release=tag.endswith(('up','ease'))
        early=opt if use else ref
        rel=opt if only_release else ref
        check(audit_obs(early,first)==(tag if use else ''),'wrong timing')
        check(audit_obs(rel,original)==(tag if only_release else ''),'wrong release')
        rows.append(dict(seed=s,tile=opt['tile'],tag=tag,F_hit=ref['hit'],K_hit=rel['hit'],L_hit=opt['hit'],
           at_144=early['hit'],F_G=ref['G'],K_G=rel['G'],L_G=opt['G'],G_144=early['G'],
           F_unsafe=ref['violation'],K_unsafe=rel['violation'],L_unsafe=opt['violation'],
           at_144_unsafe=early['violation'],release_proof=rel['sequence'],timing_proof=early['sequence']))
    table(c/'timing.csv',rows)
    print(Counter(x['tag']or 'none'for x in rows))
    print('F, K, L, 144',*[sum(r[t]for r in rows)for t in ('F_hit','K_hit','L_hit','at_144')])
def run():
    spec,meta,db=load76('refine',True)
    check(spec==intent(),'refinement drift')
    check(stats80.machine('refine')==stats80.machine('learn'),'platform')
    inputs=spec['arms']
    for s,u in db.items():
        check(set(u)==set(inputs),'missing pair')
        for v in u.values():stats80.validate_endpoint(v)
    pairs=[('J','F'),('J','L'),('F','L')]
    full,comparisons=stats80.build_stats(db,inputs,pairs)
    p=ROOT/'paired/refine'
    table(p/'arms.csv',full);table(p/'contrasts.csv',comparisons)
    rows=[{k:v for k,v in r.items() if k not in ('events','obs')}for u in db.values()for r in u.values()]
    table(p/'endpoints.csv',rows)
    secondary(spec,db,'F','L',p)
    save(p/'provenance.json',dict(study=digest(spec),records=meta['records'],uid=meta['uid'],
         seed=stats80.RSEED,reps=stats80.REPS,job=meta['job'],workers=len(meta['workers']),
         elapsed=meta['elapsed'],summary=digest(comparisons),role='additional development'))
    for r in full:print(r['arm'],r['hit'],r['n'],round(r['mean_G'],5),r['unsafe'])
    for q in comparisons:print(q['ref'],q['alt'],q['win'],q['loss'],q['new_unsafe'],q['new_rejected'],q['new_early'],q['mean_G'])
if __name__=='__main__':
    if sys.argv[1:]==['register']:register(intent())
    elif sys.argv[1:]==['review']:run()
    else:raise ValueError('register or review only')
