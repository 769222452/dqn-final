from bench import *
from adaptive17 import learn, return_guard as guard
def inputs(r):
    j,a=prior(r)
    d,base=heads(r)
    actor=flights.model(j['actor'])
    y=data(r)
    history=[]
    jobs=c.read(ROOT/'fit.json')
    g=r+11
    for k,v in jobs.items():
        if v['r']!=r:continue
        z=json.loads(gzip.decompress((ROOT/'fit'/(k+'.gz')).read_bytes()))
        record=z.pop('data')
        assert z==dict(key=digest(jobs),name=k,case=v['case'],actor=j['actor'],mode=c.LABEL,body_hash=digest(record))
        assert flights.check_flight(record,v['case'],j['actor'],c.LABEL)['hit']==v['student']
        history.append(dict(generation=g,split="fit",case=v['case'],student=record,teacher=dict(row=dict(hit=v['teacher']))))
    # Rebuild the prior C arm exactly, including the same donors for repeat flights.
    entries=[dict(case=e['case'],origin=e['origin'],group=next(x['group'] for x in prior(e['origin'])[0]['selected']
             if x['case']==e['case']),actions=[e['proposal']],index=e['index'],last=0,visits=e['visit']-1)
             for e in y['rows']]
    rows=deepcopy(j['selected'])
    jobs={}
    for i,row in enumerate(rows):
        row['actual_period']=next(k for k,(lo,hi) in b.SPEC['periods'].items() if lo<=row['index']<=hi)
        jobs[f'{i:02d}_ref']=None
        for k,t in enumerate(row['trials']):
            if not t['skipped']:jobs[f'{i:02d}_{k}']=None
    chosen=m.schedule(entries,r,rows,jobs,80)
    assert sorted(x['case']['case_id'] for x in chosen)==sorted(x['case']['case_id'] for x in y['rows'])
    omitted={(row['case']['case_id'],tuple(t['action'])) for row in rows for t in row['trials']
             if t.get('skipped')=='reserved_for_retest'}
    samples=[x for x in a['examples'] if (x['case_id'],tuple(x['action'])) not in omitted]+y['examples']
    arm=c.read(OLD/'combined/jobs.json')['schedule'][f'r{r:02d}_retest_0']
    assert arm['batch']==digest(samples)
    old=c.read(OLD/f"combined/models/{arm['actor']}.json")
    pc.verify_policy(old,cfg=c.CFG)
    batch=dict(examples=samples,actor=j['actor'],memory=dict(rows=[]))
    for i,item in enumerate(y['rows']):
        pathname=OLD/f'retest/r{r:02d}/refs/m{i}_ref.json.gz'
        assert file_sha256(pathname)==y['refs'][f'm{i}_ref']
        ref=json.loads(gzip.decompress(pathname.read_bytes()))['record']
        row=b.roll.verify(ref,item['case'],j['actor'])
        entry=dict(case=item['case'],reference_hit=row['hit'],collector=j['actor'])
        if row['hit']:
            entry['protected_visit']=dict(source=ref['sha256'],observations=[u['obs'] for u in ref['decisions']])
        batch['memory']['rows'].append(entry)
    ctx=rl.protection(history,g,batch)
    for head,w in d['imitation_heads'].items():
        check(rl.improve(head,w,*pc.feature_scale(base,initial=head=='plan'),batch)[0]==old[head+'_head'],'C replay')
    return batch,ctx,d,base,actor
def make():
    plans={}
    for r in (2,3,17):
        batch,ctx,d,base,actor=inputs(r)
        mid,blend=guard.blend(actor,d['imitation_heads'],ctx)
        joint=guard.Joint(ctx,actor,mid)
        proof=digest([blend,batch])
        after={};updates={}
        for head in ('plan','correction'):
            w=mid[head]
            after[head],updates[head]=rl.improve(head,w,*pc.feature_scale(base,initial=head=='plan'),batch,protection=ctx,joint=joint)
        print(r,blend,[(k,v['changed'],v['retention']) for k,v in updates.items()],flush=True)
        for arm,weights,up in [('E',after,updates),]:
            h=pack(base,d,arm,weights,up,proof)
            plans.update(queue(r,arm,h))
        if r==17:plans.update({k:v for k,v in queue(r,'K',actor['sha256']).items() if '_p' in k})
        save(ROOT/f'finalproof{r}.json',dict(stats=blend,updates=updates,context=ctx['sha256'],batch=digest(batch)))
    return plans
if __name__=='__main__':
    init_worker()
    jobs=make()
    if '--check' in sys.argv:
        assert c.read(ROOT/'final.json')==jobs
    else:run('final',jobs,5)
