"""Verify selected complete raw T6 trajectories against the sealed receipt before inspection."""
from results76 import *
import safety63
from student34 import first_change

def load_raw(tag,name):
    spec,meta,rows=load76(tag)
    path=STORE/(bundle(tag)[1]['key']+'_'+name+'.tar')
    uid=meta['uid'];out={}
    with tarfile.open(path) as t:
        for entry in t:
            key=Path(entry.name).stem
            check(entry.name=='raw/'+uid[:20]+'/'+key+'.xz' and entry.isfile() and key not in out,'key')
            s,a=key.split('_',1);r=rows[s][a]
            b=t.extractfile(entry).read()
            check(sha(b)==r['sha'] and len(b)==r['size'],'trajectory mismatch')
            f=json.loads(lzma.decompress(b));m=f['stamp'];u=f['body']
            check(m['key']==key and m['uid']==uid and m['method']==a and m['extra']==pulse76.FROZEN and
                m['case']['case_id']==r['task'],'case identity')
            check(all(r[k]==v for k,v in safety63.evidence(u).items()),'endpoint')
            check(r['sequence']==digest([u['data'][k] for k in ('plans','requests','execution','steps')]),
                  'sequence')
            check(not u.get('restart_s',0),'not complete')
            out[key]=u
    check(out,'empty raw export')
    return out

def first_difference(x,y):
    # A changed high-level proposal may be clipped/quantized without changing the
    # physical state. Time below refers to the beginning of the affected 3 s step.
    t=first_change(x,y)
    d,e=x['data'],y['data']
    def change(k,fields,dt):
        return next((i*dt for i,(a,b) in enumerate(zip(d[k],e[k])) if
                     any(a[f]!=b[f]for f in fields)),None)
    return dict(**t,gear_s=change('requests',['requested_w'],12),
        continuous_cl_s=change('requests',['continuous_cl'],12),
        cl_step_s=change('requests',['delta_cl'],12),tracked_target_s=change('execution',['cl_target'],3),
        certified_cl_s=change('execution',['certified_cl'],3),
        geometry_s=change('execution',['source','target'],3))

def investigate():
    data=load_raw('scout','diagnostic')
    check(len(data)==172,'exposure')
    out=[];trace=[]
    for k,u in sorted(data.items()):
        s,a=k.split('_',1)
        ref=data[s+'_J']
        diff=first_difference(ref,u)
        stats=safety63.evidence(u)
        out.append(dict(seed=s,arm=a,**stats,**diff))
        if s not in ('764380933','764380350') or a not in ('J','veto','p3_ease','limit','near','p5_down','earlycap'):continue
        for i,q in enumerate(u['decisions']):
            o=q['obs']
            for item in u['data']['requests'][4*i:4*i+4]:
                t=int(item['t']);idx=min(t//400,2)
                e=u['data']['execution'][t//3]
                steps=u['data']['steps'][t//3:t//3+4]
                trace.append(dict(seed=s,arm=a,time=t,tick=q['t'],
                     q_at_tick_kPa=80.*(.9+.1*o[7]),density_at_tick=1.+.1*o[6],gamma_at_tick=o[2]*.1,
                     r_cmd=item['retained'][idx],r_flown=item['capped'][idx],
                     w=item['requested_w'],continuous_cl=item['continuous_cl'],delta_cl=item['delta_cl'],
                     commanded_cl=e['cl_target'],certified_cl=e['certified_cl'],committed=e['committed'],
                     source=e['source'],target=e['target'],min_constraint_margin=min(p[11]for p in steps),
                     signal=steps[-1][12]))
    root=ROOT/'sensitivity'
    table(root/'certified_changes.csv',out)
    table(root/'pressure.csv',trace)
    for r in out:
        if r['seed'].endswith(('933','350')) and r['arm']in ('veto','limit','near','release','earlycap','p3_ease','p5_down'):
            print(r['seed'][-3:],r['arm'],*(r[k]for k in ('plan_s','continuous_cl_s','cl_step_s','gear_s','tracked_target_s','certified_cl_s','geometry_s','physical_s')),round(r['q_peak_kpa'],4),r['hit'])
if __name__=='__main__':investigate()
