"""Summarize signed discrepancies without using them to choose deployment actions."""
from bench import *
from compare34 import by
import population

def subgroup(r):
    if r['cause']=='short':return 'short_over25' if float(r['end_d'])< -25. else 'short_5to25'
    if r['cause']=='hit':return 'shared' if r['pair']=='11' else 'student_only'
    return r['cause']

def run(k):
    folder=D/'reports'/k
    rows=readt(folder/'states.csv')
    for r in rows:r['sub']=subgroup(r)
    buf=[]
    for g,w in by(rows,'sub').items():
        for t in sorted(set(int(r['t']) for r in w)):
            a=[r for r in w if int(r['t'])==t]
            z=dict(group=g,t=t,n=len(a),teacher_hit=sum(x['pair'][-1]=='1'for x in a))
            for key in ['range_now','speed','height_km','w','r_eff','q_ratio','k','a']:
                d=np.array([float(r['I_'+key])-float(r['T_'+key])for r in a])
                z.update({key+'_med':float(np.median(d)),key+'_mae':float(np.mean(abs(d))),
                          key+'_lower':float(np.quantile(d,.25)),key+'_upper':float(np.quantile(d,.75))})
            buf.append(z)
    table(folder/'mechanisms.csv',buf)
    uid,rs=verified(k)
    a=[]
    for x in population.cases(k):
        rec=[rs[x['seed']+'_'+tag]for tag in 'IT']
        i,t=[unpack(uid,r['key'],r['sha'])['data'] for r in rec]
        def first(key,fields,dt):
            for j,(l,r) in enumerate(zip(i[key],t[key])):
                if any(l[v]!=r[v] for v in fields):return j*dt
            return None
        a.append(dict(seed=x['seed'],tile=x['tile'],I_hit=rec[0]['hit'],T_hit=rec[1]['hit'],I_d=rec[0]['d'],T_d=rec[1]['d'],
               cmd_s=first('requests',['action'],12),w_s=first('requests',['requested_w'],12),
               cl_s=first('requests',['delta_cl'],12),exec_s=first('execution',['certified_index','target','committed'],3),
               trajectory_s=first('steps',[2,3,4,5],3),common_length_s=min(rec[0]['time'],rec[1]['time'])))
    table(folder/'first_difference.csv',a)
if __name__=='__main__':
    for k in sys.argv[1:]:run(k)
