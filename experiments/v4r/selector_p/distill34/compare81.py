"""Conservative replay mask. Reflight every different deployment action plus controls."""
from results76 import *
from design76 import register,plan
import screen79 as sc, select81,deploy78,timed39
from collections import Counter
BOX=ROOT/'audit81'

def bundle81():
    spec,meta,data=load76('learn')
    fit=read(sc.AREA/'frozen.json')
    check(meta['records']==fit['model_source'],'calibration drift')
    a=[v for r in data.values() if (v:=sc.late_loss(r['J'])) is not None]
    check(len(a)==fit['n']==171,'calibration support')
    q=float(np.quantile(a,.9))
    opt={k:dict(version=81,config=select81.config(fit['config'],q,t,m))for k,t,m in
         [('F','off','reserve'),('K','any','reserve'),('U','off','all'),('H','first','reserve')]}
    return opt,spec,data

def build():
    opt,spec,data=bundle81()
    m=pulse76.verify_parent(read(D/'freeze/confirm.json'));j=timed39.actor(m)
    rules={key:select81.actor(j,m,opt[key]['config'])for key in ('K','U')}
    actual={};records=[]
    diag={q['seed']:q for q in readt(sc.AREA/'diagnostic.csv')}
    check(len(diag)==3203,'missing probe')
    for group in ('learn',*sc.OLD):
        gen=sc.learn_iter(spec,data) if group=='learn' else sc.past(group)
        tally=Counter()
        for x,r,obs in gen:
            s=x['seed'];old=diag[s]
            check(s not in actual and old['group']==group and int(old['J_hit'])==r['hit'],'reference drift')
            actual[s]=x
            rec=dict(group=group,seed=s,tile=x['tile'],parent_hit=r['hit'],parent_G=r['G'],parent_sha=r['sha'])
            for key,rule in rules.items():
                a=deploy78.replay(obs,rule,j)
                rec[key+'_first']=a['step']
                if a['step'] is not None:tally[key]+=1
                rec[key+'_reason']=a['new']
            # Include all earlier harms on all corpora, and both safety sentinels.
            rec['veto']=int(old['A_hit']<old['J_hit'])
            rec['sent']=int(any(rec[k+'_first']is not None for k in rules)or rec['veto']or s in ('764770199','764770284'))
            records.append(rec)
            if rec['sent']:tally['sent']+=1
        print(group,tally,flush=True)
    check(len(actual)==len(records)==3203,'missing replay')
    pool={a['seed']:a for a in read(ROOT/'scout.json')['tasks']}
    pool.update({r['seed']:actual[r['seed']]for r in records if r['sent']})
    for r in records:r['sent']=int(r['seed']in pool)
    table(BOX/'action_mask.csv',records)
    save(BOX/'recipes.json',opt)
    register(plan('verify',list(pool.values()),['J','F','K','U'],
       'Pre-development diagnostics only. Zero-start any changed action, safety sentinels, 26 stress tasks and all previous probe losses.',
        recipes={k:opt[k]for k in ('F','K','U')},trace=['K','F'],
        mask=sha((BOX/'action_mask.csv').read_bytes())))
if __name__=='__main__':build()
