"""Counterexamples and observed differences without treating a best-in-hindsight choice as a new policy."""
from .stats import *
def main():
    q=frame();rows=[];pair=[];focus=[];isolated=[]
    for panel in PANELS:
        ks=ids(panel)
        for k in ks:
            z=q['zero'][k];a=q['w2'][k];b=q['all'][k];l=q['legacy'][k]
            mon=[*SINGLE,'all','legacy','long','seven','dense','guard']
            selected=['zero',*mon]
            s=dict(panel=panel,k=k,D=z['targetD'],V=z['targetV'],qzero=z['q0'],q2=z['q1'],q4=z['q2'],
                q6=z['q3'],q8=z['q4'],q10=z['q5'],matches=' '.join(m for m in selected if q[m][k]['hit']),
                misses=' '.join(m for m in selected if not q[m][k]['hit']))
            if s['misses']:rows.append(s)
            if not z['hit'] or not l['hit'] or not a['hit'] or not b['hit']:
                for m in selected:
                    r=q[m][k]
                    focus.append(dict(panel=panel,k=k,role=m,simulated=r['simulated'],dd=r['dd'],dv=r['dv'],hit=r['hit'],
                        switches=r['switches'],q0=r['q0'],q2=r['q1'],q4=r['q2'],q6=r['q3'],q8=r['q4'],q10=r['q5'],
                        changed_time=r['first_shape'],relative_to=r['ref'],launch_cl=r['chosen'],
                        intervention=r['event_times'],category=r['category']))
            if a['hit']!=b['hit'] or a['hit']!=z['hit']:
                Za=get('zero',k)
                for m in ('w2','all'):
                    bb=get(m,k);ch=compare(Za,bb)
                    t=ch['first_shape']
                    E=Za['execution'];F=bb['execution']
                    du={} if t==''else dict(first_shape=t,first_level=E[t//3]['requested_w'],arm_level=F[t//3]['requested_w'],
                        from_target=E[t//3]['target'],to_target=F[t//3]['target'])
                    isolated.append(dict(panel=panel,k=k,role=m,base_hit=z['hit'],arm_hit=q[m][k]['hit'],
                        first_shape=du.get('first_shape',''),w=du.get('first_level',''),arm_w=du.get('arm_level',''),
                        from_index=du.get('from_target',''),to_index=du.get('to_target',''),
                        first_state=ch['first_state'],dd=z['dd'],dd_arm=q[m][k]['dd'],dv=z['dv'],dv_arm=q[m][k]['dv']))
        for r,m in [('zero','legacy'),('zero','long'),('zero','seven'),('zero','dense'),('legacy','seven'),('w2','all')]:
            v=stats(panel,m,ks,q[r],q[m],r)
            pair.append({j:v[j]for j in ['panel','role','ref','N','hits','reference','improved','lost','pp','lo','hi','gain','glo','ghi']})
    table('pairs_extra.csv',pair);table('cases.csv',rows);table('detail.csv',focus)
    if isolated:table('shape_flips.csv',isolated)
    print('Same miss all',[(r['panel'],r['k'])for r in rows if not r['matches']])
    print('Switches of outcome against zero',len(isolated))
if __name__=='__main__':main()
