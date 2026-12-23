"""Trajectory-level paired accounting. No selection on hold/dev."""
from .alerts import *
from math import comb
from statistics import mean
def code(k):return f'{k%1000:03}'
def labels(ls):return '、'.join(map(code,sorted(ls))) or '无'
def signed(r):return f"{r['dD']:+.2f} / {r['dV']:+.2f}"
def run_stats(a):
    ok=[r for r in a if not r['failed']]
    return dict(n=len(a),hits=sum(r['hit']for r in a),g=mean(r['G']for r in a),
                distance=mean(abs(r['dD'])for r in ok)if ok else None,velocity=mean(abs(r['dV'])for r in ok)if ok else None,
                fail=sum(r['failed']for r in a),viol=sum(r['physical']for r in a),mean_sw=mean(r['switches']for r in a),
                seconds=mean(r['seconds']for r in a),inference_ms=mean(r['score_time']*1000 for r in a),
                safety=min(r['min_margin']for r in a),categories=dict(Counter(r['category'] for r in a)))
def paired(b,x,scale):
    check(len(x)==len(b) and [v['k']for v in b]==[v['k']for v in x],'pairing')
    for a,z in zip(b,x):
        check(a['hit']==z['base_hit'] and a['G']==z['base_G'] and a['start']==z['start'],'incorrect pairing')
    gain=[r['k']for r in x if r['hit'] and not r['base_hit']]
    loss=[r['k']for r in x if not r['hit'] and r['base_hit']]
    n=len(gain)+len(loss)
    deltas=np.array([[100*(int(z['hit'])-int(a['hit'])),z['G']-a['G']] for a,z in zip(b,x)])
    idx=np.random.default_rng(1700+scale).integers(0,len(x),(20000,len(x)))
    dr=100*(len(gain)-len(loss))/len(x)
    ci=np.quantile(deltas[idx].mean(axis=1),[.025,.975],axis=0).T.tolist()
    return dict(plus=gain,minus=loss,pp=dr,dG=deltas[:,1].mean().item(),ci_pp=ci[0],ci_G=ci[1],
        exact=min(1.,2*sum(comb(n,j) for j in range(min(len(gain),len(loss))+1))/(2**n)),
        alerts=perf(x[0]['split'],[x0['start']!='' for x0 in x],[not v['hit'] for v in b]),
        actions=sum(r['applied']for r in x),shape=sum(r['n_shape']>0 for r in x),trajectory=sum(r['n_state']>0 for r in x),
        trigger=dict(Counter(str(r['start'])for r in x if r['start']!='')),baseline=run_stats(b),policy=run_stats(x))
def scenarios():
    result={};all_rows=[]
    for i,tag in enumerate(('fit','hold','dev')):
        p=rows(tag)
        x=[r for r in p if r['role']=='final']
        b=rows('baseline') if tag=='fit'else [r for r in p if r['role']=='base']
        check([r['k'] for r in x]==ids(tag),'coverage')
        s=paired(b,x,i);result[tag]=s
        all_rows+=x
        print(tag,s['baseline']['hits'],s['policy']['hits'],round(s['policy']['g'],4),s['alerts'],s['actions'],labels(s['plus']),labels(s['minus']),flush=True)
    table('全部配对.csv',all_rows)
    ok=all(s['pp']>0 and s['dG']>0 and all(s['policy'][q]<=s['baseline'][q]for q in ('fail','viol'))for s in [result['hold'],result['dev']])
    result['accepted']=ok
    save(R/'配对统计.json',result)
    return result
def efficiency(q):
    return dict(count=len(q),unique=len({(r['k'],r['path'])for r in q}),alerts=len(set(r['k'] for r in q)),
       hit=sum(r['hit']for r in q),rescued=len({r['k']for r in q if r['hit'] and not r['base_hit']}),
       zero=sum(r['gain']==0 for r in q),positive=sum(r['gain']>0 for r in q),negative=sum(r['gain']<0 for r in q),
       same=sum(r['n_state']==0 for r in q),changed_geom=sum(r['n_shape']>0 for r in q),
       more_range=sum(r['deltaD']>0 and not r['failed']for r in q),fail=sum(r['failed']for r in q),
       physical=sum(r['physical']for r in q),seconds=sum(r['seconds']for r in q))
def training():
    a=rows('actions');b=rows('baseline')
    check(len(a)==26*sum(r['start']!=''for r in b),'coverage')
    acts=[dict(option=m,coeffs=spec['action'],**efficiency([r for r in a if r['role']==m])) for m,spec in options().items()]
    table('训练动作效果.csv',acts)
    out=[dict(time=t,**efficiency([r for r in a if r['start']==t])) for t in TIMES]+[dict(time='overall',**efficiency(a))]
    table('各阶段训练效果.csv',out)
    print(*out,sep='\n')
    return out
def previous(b):
    prior=Path(os.environ['RANGE9_OUT'])/'review'
    proofs=[]
    for name in ('既往证据.csv','全部复飞.csv'):
        for p in read_csv(prior/name):
            k=int(p['k']);m=p['role']
            if k not in b or p['hit']!='True' or m.startswith('fixed'):continue
            check(float(p['goal_km'])==b[k]['targetD']and float(p['goal_mps'])==b[k]['targetV']and
                  abs(float(p['dD_km']))<=5 and abs(float(p['dV_mps']))<=25 and p['failed']==p['physical']=='False'
                  and float(p['t'])==1200 and p['category']=='COMPLETED_HIT','evidence drift')
            kind='direct' if m in ('pulse_96_1','late1152')else 'plan'
            proofs.append(dict(k=k,origin=name,kind=kind,role=m,dD=p['dD_km'],dV=p['dV_mps'],G=p['G'],
                   min_margin=p['margin'],source_sha=file_sha256(prior/name)))
    table('旧证据摘录.csv',proofs)
    print('previous plan',labels(set(r['k']for r in proofs if r['kind']=='plan')),'direct',labels(set(r['k']for r in proofs if r['kind']=='direct')))
    return proofs
def diagnose():
    q=rows('diagnostic');x=rows('dev')
    b={r['k']:r for r in x if not r['base_hit']and r['role']=='base'}
    y={r['k']:r for r in x if r['role']=='final'}
    check(len(b)==19 and len(q)==39*19,'coverage')
    prior=previous(b)
    per=[]
    for k,old in sorted(b.items()):
        z=[r for r in q if r['k']==k]
        check(len(z)==len({r['role']for r in z})==39,'case coverage')
        a=y[k]
        h=[r for r in z if r['hit']]
        p=[r for r in prior if r['k']==k and r['kind']=='plan']
        v=[r for r in prior if r['k']==k and r['kind']=='direct']
        complete=[r for r in z+[a,old] if not r['failed']]
        best=min(complete,key=lambda r:r['dist'])
        fast=[r for r in complete if abs(r['dV'])<=25.]
        far=max(fast,key=lambda r:r['dD'])if fast else None
        per.append(dict(k=k,goalD=a['targetD'],goalV=a['targetV'],baseline_D=a['base_dD'],baseline_V=a['base_dV'],
            final=a['hit'],final_D=a['dD'],final_V=a['dV'],warn=a['start'],intervention=a['applied'],
            paths=len(set(r['path']for r in z)),hits=len(h),winning=' '.join(r['role']for r in h),old_plan=' '.join(r['role']for r in p),
            old_direct=' '.join(r['role']for r in v),evidence=bool(h or a['hit']or p or v),
            first_found=bool((h or a['hit'])and not(p or v)),best=best['role'],best_D=best['dD'],best_V=best['dV'],
            far=far['dD'] if far else None,farV=far['dV'] if far else None,far_role=far['role']if far else None,
            physical=sum(r['physical']for r in z),fail=sum(r['failed']for r in z)))
    table('原19例证据矩阵.csv',per)
    print('diagnostic',efficiency(q),'new',labels([v['k']for v in per if v['first_found']]),'unknown',labels([v['k']for v in per if not v['evidence']]))
    out=[dict(role=m,**spec,**efficiency([r for r in q if r['role']==m]))for m,spec in diagnostic().items()]
    table('39项干预.csv',out)
    return per
if __name__=='__main__':
    for tag in sys.argv[1:]:dict(actions=training,paired=scenarios,diagnostic=diagnose)[tag]()
