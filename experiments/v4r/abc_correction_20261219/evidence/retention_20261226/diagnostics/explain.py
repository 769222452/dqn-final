"""Read-only diagnosis of 18 archived fit flights. No dynamics, fitting or model writes."""
from pathlib import Path
import os,sys,gzip,json,csv,hashlib
P=Path(os.environ['OLD'])
AUD=Path(os.environ['AUD'])
D=P.parent/'trace'
D.mkdir(exist_ok=True)
import center17 as c
from target_rl.joint_plan import nearest_index
pc,np=c.pc,c.np
CASE='cv17_fit_58102069_0'
def read(path):return json.loads(path.read_bytes())
def table(name,rows):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def index(name):
    with (P/name).open(encoding='utf-8-sig') as f:
        return [q for q in csv.DictReader(f) if q['case']==CASE]
archive={(int(q['r']),q['arm']):q for q in index('flights.csv')}
paired={(int(q['r']),q['left'],q['right']):q for q in index('paired.csv')}
arms={'A':'fresh','B':'reduced','C':'retest','K':'collector','I':'intervention','M':'memory_only'}
def load(r,i,k):
    root=P/('ablation' if k=='B' else 'combined' if k in 'AC' else 'retest')
    name=(f'raw/r{r:02d}_{arms[k]}_{i}' if k in 'ABC' else f'r{r:02d}/'+
          {'K':f'refs/m{i}_ref','I':f'pairs/m{i}','M':f'after/after{i}'}[k])
    path=root/(name+'.json.gz')
    raw=path.read_bytes()
    row=archive[r,arms[k]]
    assert hashlib.sha256(raw).hexdigest()==row['sha256']
    rec=json.loads(gzip.decompress(raw))['record']
    assert rec['case']['case_id']==CASE and rec['actor']==row['actor']
    assert rec['sha256']==c.digest({k:x for k,x in rec.items() if k!='sha256'})
    d=rec['data']
    assert not d['labels'] and d['row']['controller']['kind']=='student' and d['row']['t_end']==1200
    assert [len(d[k]) for k in ['plans','requests','steps','execution']]==[25,100,400,400]
    model=read(root/'models'/(rec['actor']+'.json'))
    assert model['sha256']==rec['actor']==c.digest({k:x for k,x in model.items() if k!='sha256'})
    for j,q in enumerate(rec['decisions']):
        assert np.allclose(infer(model,q),q['base'],rtol=0,atol=1e-12)
        assert d['plans'][j]==[q['t'],q['action']]
    return rec,model
def infer(p,q,prev=None):
    initial=q['index']==0
    h='plan' if initial else 'correction'
    mu,sd=pc.feature_scale(p,initial=initial)
    obs=np.array(q['obs'])
    if not initial:obs[-6:]=q['prev'] if prev is None else prev
    z=pc.forward([np.array(x) for x in p[h+'_head']],((obs-mu)/sd)[None,:])[0][0]
    lo,hi=np.array(p['bounds'])
    delta=np.array(p['delta'])
    return pc.squash(z,lo,hi) if initial else np.clip(obs[-6:]+pc.squash(z,-delta,delta),lo,hi)
def different(l,r,f=lambda q:q):
    return [i for i,(a,b) in enumerate(zip(l,r,strict=True)) if f(a)!=f(b)]
def first(ids,dt,offset=0):return ids[0]*dt+offset if ids else None
def summary(r,a,b):
    l,m=recs[a],recs[b]
    x,y=l['data'],m['data']
    assert l['case']==m['case']
    plans=different(x['plans'],y['plans'])
    req=different(x['requests'],y['requests'],lambda q:q['action'])
    exe=different(x['execution'],y['execution'],lambda q:tuple(q[k] for k in ('committed','certified_index','source','target')))
    state=different(x['steps'],y['steps'],lambda s:s[2:6])
    morph=different(x['execution'],y['execution'],lambda q:(q['source'],q['target']))
    wbin=different(x['requests'],y['requests'],lambda q:q['requested_w'])
    f=first(req,12)
    assert (str(f) if f is not None else '')==paired[r,arms[a],arms[b]]['first_different_request_s']
    ex=exe[0] if exe else 0
    assert x['steps'][:4*req[0]]==y['steps'][:4*req[0]] if req else x['steps']==y['steps']
    info=dict(round=r,pair=a+b,first_plan=first(plans,48),first_request=f,first_execution=first(exe,3),
              first_state_end=first(state,3,3),first_requested_w=first(wbin,12),first_morph=first(morph,3),
              n_req=len(req),n_exe=len(exe),n_states=len(state))
    for k,d in zip('LR',(x,y)):
        for field in ['hit','dD_km','dV_mps','G','n_switches']:
            info[k+'_'+field]=d['row'][field]
    j=req[0] if req else 0
    xl,yl=x['requests'][j],y['requests'][j]
    prior=x['steps'][4*j-1][6] if j else l['decisions'][0]['obs'][16]/10
    levels=c.CFG['actions']['cl_levels']
    cuts=[prior+(u+v)/2 for u,v in zip(levels,levels[1:]) if min(xl['continuous_cl'],yl['continuous_cl'])<prior+(u+v)/2<max(xl['continuous_cl'],yl['continuous_cl'])]
    info.update(plan_for_request=48*(j//4) if req else None,cl_prev=prior if req else None,cl_boundaries=json.dumps(cuts))
    for k,qq,d in zip('LR',(xl,yl),(x,y)):
        for field in ('action','continuous_cl','delta_cl','continuous_w','requested_w'):
            info[k+'_'+field]=qq[field] if req else None
        info[k+'_r0']=qq['retained'][0] if req else None
        info[k+'_cl_margin']=qq['continuous_cl']-cuts[0] if len(cuts)==1 else None
        for field in ('certified_cl','source','target'):
            info[k+'_exec_'+field]=d['execution'][ex][field] if exe else None
        assert levels[nearest_index(levels,qq['continuous_cl']-prior)]==qq['delta_cl']
        assert j*12<400 and qq['retained'][0]==qq['capped'][0]
    pairs.append(info)
    for t in range(0,1201,12):
        if not t:continue
        s,u=x['steps'][t//3-1],y['steps'][t//3-1]
        qa,qb=x['requests'][t//12-1],y['requests'][t//12-1]
        ea,eb=x['execution'][t//3-4],y['execution'][t//3-4]
        tracks.append(dict(round=r,pair=a+b,request_s=t-12,
                           left_w=qa['continuous_w'],right_w=qb['continuous_w'],
                           left_request_w=qa['requested_w'],right_request_w=qb['requested_w'],
                           left_target_at_request=ea['target'],right_target_at_request=eb['target'],
                           left_action=qa['action'],right_action=qb['action'],
                           end_s=t,right_minus_left_h_m=u[2]-s[2],
                           dv_mps=u[3]-s[3],dgamma_rad=u[4]-s[4],dD_km=(u[5]-s[5])/1000))
    if not req or a=='K':return
    # Frozen observation prefixes. Substitute only plan memory and the two network heads.
    # At each identical state, law_cl is affine in 1/r (uncapped phase 0).
    # Stop evaluating a hybrid at its first disagreement with the left arm.
    hybrids=[(a,a),(b,b),(b,a),(a,b),('D','D')]
    for plan,corr in hybrids:
        u=None
        for n in range(j+1):
            q,z=l['decisions'][n//4],m['decisions'][n//4]
            assert q['obs'][:-6]==z['obs'][:-6]
            if n%4==0:
                u=infer(models[corr if n else plan],q,u)
            ql,qr=x['requests'][n],y['requests'][n]
            l0,r0=ql['capped'][0],qr['capped'][0]
            assert l0!=r0 and max(u[0],l0,r0)<=max(ql['capped'][:3])
            # Both held points use the actual current state. Interpolation here uses no trajectory model.
            cl=ql['continuous_cl']+(qr['continuous_cl']-ql['continuous_cl'])*(1/u[0]-1/l0)/(1/r0-1/l0)
            old=x['steps'][4*n-1][6] if n else l['decisions'][0]['obs'][16]/10
            ic=nearest_index(levels,cl-old)
            iw=nearest_index(c.CFG['actions']['morph_levels'],u[3])
            action=6*ic+iw
            if plan==corr and plan in [a,b]:
                qq=ql if plan==a else qr
                assert action==qq['action'] and np.allclose(qq['retained'],u,atol=1e-12,rtol=0)
            if action!=ql['action'] or n==j:
                probes.append(dict(round=r,pair=a+b,initial=plan,correction=corr,through_s=n*12,
                    first_diff_or_none=n*12 if action!=ql['action'] else None,
                    r0=u[0],cl=cl,w=u[3],action=action,left=ql['action'],right=qr['action']))
                break
    q=l['decisions'][j//4]
    direct=infer(models[b],q)[0]-xl['retained'][0]
    total=yl['retained'][0]-xl['retained'][0]
    shifts.append(dict(round=r,pair=a+b,step_s=q['t'],request_s=j*12,total_r0=total,
                      current_weights_at_left_memory=direct,previous_memory_at_right_weights=total-direct,
                      direct_reverse=yl['retained'][0]-infer(models[a],m['decisions'][j//4])[0]))
pairs=[];tracks=[];probes=[];shifts=[];updates=[]
for r in (2,3,17):
    test=read(P/f'retest/r{r:02d}/results.json')
    i=next(i for i,e in enumerate(test['rows']) if e['case']['case_id']==CASE)
    recs,models={},{}
    for k in arms:recs[k],models[k]=load(r,i,k)
    fit=read(AUD/f'fits/r{r:02d}.json')
    assert c.digest(fit['diagnostics'])==fit['digest']
    dag=fit['diagnostics']['imitation_heads']
    models['D']=dict(models['A'],plan_head=dag['plan'],correction_head=dag['correction'])
    # Match archived data batches, including the exact donor order for the 80-flight cap.
    orig=read(AUD/f'returns/r{r:02d}/jobs.json')
    assert orig['actor']==test['spec']['actor']==recs['K']['actor']
    fresh=read(AUD/f'returns/r{r:02d}/advantages.json')['examples']
    assert c.digest(fresh)==fit['diagnostics']['identity']['return_learning']['examples']
    donors=[]
    n=len(orig['selected'])
    for j,ex in enumerate(orig['selected']):
        cid=ex['case']['case_id']
        live=[i for i,t in enumerate(ex['trials']) if not t['skipped']]
        n+=len(live)
        if ex['group']=='both_miss' and ex['index']<13 and len(live)>=3:
            rank=c.digest([r,cid,'reserve'])
            selected=ex['trials'][live[int(rank,16)%len(live)]]['action']
            donors.append((-len(live),rank,j,cid,tuple(selected)))
    omitted={(v[-2],v[-1]) for v in sorted(donors)[:max(0,n+2*len(test['rows'])-80)]}
    reduced=[e for e in fresh if (e['case_id'],tuple(e['action'])) not in omitted]
    batches={'A':fresh,'B':reduced,'C':reduced+test['examples']}
    for k in 'ABC':
        p=models[k]
        job=read(P/('ablation' if k=='B' else 'combined')/'jobs.json')['schedule'][f'r{r:02d}_{arms[k]}_{i}']
        assert job['actor']==p['sha256'] and job['source']==c.digest(fit)
        assert p['fit_identity']['diagnostic_batch']==job['batch']==c.digest(batches[k])
        assert all(p[x]==models['A'][x] for x in ('obs_mean','obs_std','drag_model','delta','phases','bounds','certifier_q_margin'))
        for h in ('plan','correction'):
            stats=p['return_updates'][h]
            assert c.digest(dag[h])==stats['before_sha256'] and c.digest(p[h+'_head'])==stats['after_sha256']
            assert dag[h][:-2]==p[h+'_head'][:-2]
        u=recs[k]['decisions'][0]
        proposal=np.array(test['rows'][i]['intervention']['action'])
        base=np.array(recs['K']['decisions'][0]['action'])
        scale=np.diff(p['bounds'],axis=0)[0]
        vec=(proposal-base)/scale
        vec/=np.linalg.norm(vec)
        change=(np.array(u['action'])-infer(models['D'],u))/scale
        updates.append(dict(round=r,arm=k,advantage=test['rows'][i]['advantage'],
                            r0_dagger=infer(models['D'],u)[0],r0_start=u['action'][0],w0_dagger=infer(models['D'],u)[3],
                            w0_start=u['action'][3],projection_on_intervention=np.dot(change,vec),
                            plan_solver=p['return_updates']['plan']['solver']['method'],
                            correction_solver=p['return_updates']['correction']['solver']['method'],
                            retest_pairs_in_fit=json.dumps([[e['case_id'],e['index'],e['advantage']] for e in test['examples']] if k=='C' else [])))
    for a,b in ('AB','BC','AC','KI','KM'):summary(r,a,b)
for file,data in [('first.csv',pairs),('trajectory.csv',tracks),('head_swap.csv',probes),('drift.csv',shifts),('updates.csv',updates)]:
    table(file,data)
    print(file,len(data))
