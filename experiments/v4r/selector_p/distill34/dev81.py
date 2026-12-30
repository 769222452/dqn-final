from audit81 import *
import cohort77
from design76 import register,plan

def preregister():
    opt=read(BOX/'recipes.json')
    role=sha((D/'P81_DEV_ZH.md').read_bytes())
    choices={'G':sc.BASE,**{k:opt[k]for k in ('F','K')}}
    register(plan('dev',cohort77.split('dev'),['J','G','F','K'],
         'Fresh full development, predeclared selection. No final cases.',
         recipes=choices,trace=['F','K'],dev_rules=role,verify=digest(read(BOX/'seal.json'))))

def run():
    z,meta,db,h=verify_history('dev')
    check(z['dev_rules']==sha((D/'P81_DEV_ZH.md').read_bytes()),'rule drift')
    check(z['verify']==digest(read(BOX/'seal.json')),'history drift')
    pairs=[('J','G'),('J','F'),('J','K'),('G','F'),('F','K')]
    stats80.analyze('dev','dev',pairs)
    restricted=roles({'H':read(BOX/'recipes.json')['H']})['H']
    ab=[];time=Counter()
    for x in z['tasks']:
        s=x['seed'];event=h[s,'K']
        a=db[s]
        check(not h[s,'F'],'F early')
        if not event:check(a['K']['sequence']==a['F']['sequence'],'extra effect')
        via='K' if event.startswith('p3_')else 'F'
        q=a[via]
        check(audit_obs(q,restricted)==(event if via=='K'else ''),'invalid restricted replay')
        time[event or 'none']+=1
        ab.append(dict(seed=s,tile=x['tile'],trigger=event,logged_arm=via,**{k+'_hit':a[k]['hit']for k in z['arms']},
           H_hit=q['hit'],K_G=a['K']['G'],F_G=a['F']['G'],H_G=q['G'],H_violation=q['violation'],
           delta_later=a['K']['hit']-q['hit'],H_signature=q['sequence']))
    table(ROOT/'paired/dev/timing.csv',ab)
    print(time,sum(k['H_hit']for k in ab))
if __name__=='__main__':
    if sys.argv[1:]==['register']:preregister()
    elif sys.argv[1:]==['review']:run()
    else:raise ValueError('register or review only')
