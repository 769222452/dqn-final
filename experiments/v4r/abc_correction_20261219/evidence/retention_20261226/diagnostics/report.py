"""Audit frozen matched interventions, cumulative plan memory, screening and end points."""
from bench import *
import csv, statistics
from collections import Counter
from adaptive17 import contract as t
DIR=ROOT.parent/'report'
DIR.mkdir(parents=True,exist_ok=True)
def csvfile(name,rows):
    with (DIR/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
def report():
    new={}
    for name in ['base','guard','final']:
        obj=c.read(ROOT/(name+'_rows.json'))
        assert set(obj)==set(c.read(ROOT/(name+'.json'))) and not set(obj)&set(new)
        new.update(obj)
    assert len(new)==116
    rows=[]; traces={}; identities={}
    def add(tag,r,i,arm,path,sha):
        assert file_sha256(path)==sha
        obj=json.loads(gzip.decompress(path.read_bytes()))
        d=obj.get('record',obj)['data']
        x=d['row']
        key=(tag,r,i)
        case=x['case_id']
        check(identities.setdefault(key,(case,x['seed'],x['target_range_km'],x['target_speed_mps']))==
              (case,x['seed'],x['target_range_km'],x['target_speed_mps']),'mismatched tasks')
        if tag=='new':
            assert case==points[i]['case']['case_id']
        traces.setdefault(key,{})[arm]=d
        rows.append(dict(split=tag,checkpoint=r,case_id=case,arm=arm,seed=x['seed'],policy=x['controller']['policy_sha256'],
                         **{k:x[k] for k in ('target_range_km','target_speed_mps','hit','G','dD_km','dV_mps','min_margin',
                                             'n_switches','physical_violation','failure_category','wall_s')},sha256=sha))
    points=c.read(ROOT/'panel.json')
    assert points==panel.diagnostic(grid.depths(),1,12)
    for k,q in sorted(new.items()):
        r,arm,ix=k.split('_')
        add('new' if ix[0]=='p' else 'memory',int(r[1:]),int(ix[1:]),arm,ROOT/'raw'/(k+'.gz'),q['sha'])
    past=c.read(OLD/'combined/results.json')
    for r in (2,3,17):
        y=data(r)
        for i,p in enumerate(y['rows']):
            add('memory',r,i,'K',OLD/f'retest/r{r:02d}/refs/m{i}_ref.json.gz',y['refs'][f'm{i}_ref'])
            for arm,mode in [('A','fresh'),('C','retest')]:
                q,=[q for q in past if q['case']==p['case']['case_id'] and q['round']==r and q['mode']==mode]
                add('memory',r,i,arm,OLD/f'combined/raw/r{r:02d}_{mode}_{i}.json.gz',q['sha'])
    counts=[];summary=[];pairs=[]
    for tag in ('memory','new'):
        arms='KAICGDE' if tag=='memory' else 'KICGDE'
        n=11 if tag=='memory' else 12
        for arm in arms:
            lo=[x for x in rows if x['split']==tag and x['arm']==arm]
            assert len(lo)==n
            avg=lambda k:statistics.mean(x[k] for x in lo)
            mae=lambda k:statistics.mean(abs(x[k]) for x in lo)
            counts.append(dict(split=tag,arm=arm,n=n,hits=sum(x['hit'] for x in lo),mean_G=avg('G'),
                   MAE_D_km=mae('dD_km'),MAE_V_mps=mae('dV_mps'),physical=sum(x['physical_violation'] for x in lo),
                   incomplete=sum(not x['failure_category'].startswith('COMPLETED') for x in lo),mean_switches=avg('n_switches')))
        for a,b0 in [('K','I'),('K','C'),('K','G'),('K','E'),('I','C'),('G','E'),('C','E')]+([('A','E')] if tag=='memory' else []):
            group=[]
            for (part,r,i),arms0 in sorted(traces.items()):
                if tag!=part:continue
                left,right=arms0[a],arms0[b0]
                x1,x2=left['row'],right['row']
                ac=[[s['action'] for s in d['requests']] for d in (left,right)]
                assert len(ac[0])==len(ac[1])==100
                idx=[k for k,(u,v) in enumerate(zip(*ac,strict=True)) if u!=v]
                row=dict(split=tag,checkpoint=r,case_id=x1['case_id'],arm1=a,arm2=b0,
                         rescued=int(not x1['hit'] and x2['hit']),lost=int(x1['hit'] and not x2['hit']),
                         kept=int(x1['hit'] and x2['hit']),delta_G=x2['G']-x1['G'],changed_requests=len(idx),
                         first_request_s=idx[0]*12 if idx else '',
                         changed_cl=int(any(u['certified_cl']!=v['certified_cl'] for u,v in
                                             zip(left['execution'],right['execution'],strict=True))),
                         changed_execution=sum(any(u[k]!=v[k] for k in ('certified_index','source','target'))
                                             for u,v in zip(left['execution'],right['execution'],strict=True)),
                         delta_D_km=x2['dD_km']-x1['dD_km'],delta_V_mps=x2['dV_mps']-x1['dV_mps'])
                pairs.append(row);group.append(row)
            summary.append(dict(split=tag,arm1=a,arm2=b0,n=n,**{k:sum(x[k] for x in group) for k in ('kept','rescued','lost','changed_cl')},
                                any_action_change=sum(x['changed_requests']>0 for x in group),
                                any_execution_change=sum(x['changed_execution']>0 for x in group),
                                mean_delta_G=statistics.mean(x['delta_G'] for x in group)))
    screen={}
    newrows=lambda arm:[traces['new',17,i][arm]['row'] for i in range(12)]
    for a,b0 in [('K','G'),('G','E'),('K','E'),('K','C'),('C','E')]:
        screen[a+b0]=panel.assess(points,newrows(a),newrows(b0))
    for name,values in [('outcomes',rows),('comparisons',summary),('paired',pairs),('summary',counts)]:
        csvfile(name,values)
    save(DIR/'screen.json',screen)
    print('panel',[(k,v['reasons']) for k,v in screen.items()])
    print('completed',len(rows))
if __name__=='__main__':report()
