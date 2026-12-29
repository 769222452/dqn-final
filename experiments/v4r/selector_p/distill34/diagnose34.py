"""Observe state, controller saturation and paired terminal differences without inferring feasibility."""
from bench import *
from compare34 import by,source,sample,metrics,summarize
from population import cases
from response34 import variables

def decode(uid,r):
    return unpack(uid,r['key'],r['sha'])

def at(u,j):
    d=u['data']
    if len(d['plans'])<=j:return None
    if u['decisions']:o=u['decisions'][j]['obs']
    else:o=d['labels'][j][0]
    k,a,t=variables(o)
    p=d['requests'][4*j]
    m=int(48*j//400)
    return dict(k=k,a=a,coarse_d=100*o[13],coarse_v=100*o[14],pred_valid=int(o[18]),
        range_now=1000*(o[11]-o[4]),speed=2400+800*o[1],height_km=40+10*o[0],
        q_ratio=.9+.1*o[7],w=p['requested_w'],r=p['retained'][m],
        r_eff=p['capped'][m],capped=int(p['retained'][m]>p['capped'][m]+1e-10),
        ceiling=int(p['retained'][m]>=.95-1.e-12),floor=int(p['retained'][m]<=.30+1.e-12),
        cl=p['delta_cl'],w3=p['retained'][5],r3=p['retained'][2])

def audit(k):
    folder=D/'reports'/k
    allrows=sample(k,raw=True)
    uid,rs=source(k,raw=False)
    out=summarize(folder,allrows)
    print(k,out['stats'],out['categories'])
    perf=[];epoch=[];fail=[]
    for x in allrows:
        s=x['seed']
        a,b=[decode(uid,x[t]) for t in 'IT']
        # Observation slot 24:30 includes the same U0, labels are not used by the student.
        check(a['decisions'][0]['obs']==b['data']['labels'][0][0],'not paired at start')
        for tag,u in [('I',a),('T',b)]:
            z=u['data']['row']
            ctrl=z['controller']
            perf.append(dict(seed=s,method=tag,wall_s=z['wall_s'],high_s=ctrl.get('inference_wall_s',ctrl.get('optimization_wall_s')),
                cycles=ctrl['cycles'],decision_s=z['evidence_stats']['wall_s'],certificates=z['evidence_stats']['attempted_certificates'],
                rollbacks=z['evidence_stats']['nominal_audit_rejections'],oracle=z['evidence_stats']['oracle_attempts']))
        for j in [1,4,8,9,12,15,16,17,19,20,21,22,23,24]:
            ai=at(a,j);bt=at(b,j)
            if ai is None or bt is None:continue
            epoch.append(dict(seed=s,tile=x['tile'],direction=x['direction'],cause=x['cause'],pair=x['pair'],
                       t=48*j,end_d=x['I']['d'],end_v=x['I']['v'],
                       **{'I_'+key:v for key,v in ai.items()},**{'T_'+key:v for key,v in bt.items()}))
        if not x['I']['hit']:
            fail.append(dict(seed=s,tile=x['tile'],direction=x['direction'],type=x['cause'],T_success=x['T']['hit'],
                   I_d=x['I']['d'],I_v=x['I']['v'],T_d=x['T']['d'],T_v=x['T']['v'],
                   I_G=x['I']['G'],T_G=x['T']['G'],**{'t'+str(48*j)+'_k':(at(a,j) or {}).get('k') for j in [9,12,16,17,20,22]}))
    table(folder/'timing.csv',perf)
    table(folder/'states.csv',epoch)
    if fail:table(folder/'failed_student.csv',fail)
    groups=[]
    for cause,w in by(epoch,'cause').items():
        for t,group in by(w,'t').items():
            g=dict(cause=cause,t=t,n=len(group),teacher_hit=sum(r['pair'][-1]=='1' for r in group),
                   ceiling=sum(r['I_ceiling'] for r in group),capped=sum(r['I_capped'] for r in group),
                   zero=sum(r['I_w']==0 for r in group),lower=sum(r['I_floor']for r in group),
                   predicted_excess=sum(r['I_coarse_d']>0 and r['I_pred_valid'] for r in group),
                   invalid=sum(not r['I_pred_valid'] for r in group),
                   k_positive=sum(r['I_k']>0 for r in group))
            for key in ('k','a','range_now','speed','height_km','w','r_eff','w3','r3'):
                g[key+'I']=float(np.median([r['I_'+key]for r in group]))
                g[key+'T']=float(np.median([r['T_'+key]for r in group]))
            groups.append(g)
    table(folder/'signs.csv',groups)
    for t,g in by(perf,'method').items():
        print(t,len(g),'wall_s, high_s, decision_s',np.mean([[r[i] for i in ('wall_s','high_s','decision_s')]for r in g],axis=0))
    return groups
if __name__=='__main__':
    for k in sys.argv[1:]:audit(k)
