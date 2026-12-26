"""Paired measurement diagnostics. Never infer new rewards for unflown actions."""
import csv
import gzip
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
import sys
from adaptive17.contract import c, pc, np, digest, check
from adaptive17 import return_actor
from adaptive17.trajectory import Field, Model, law_cl
from target_rl.joint_plan import nearest_index
from target_rl.scenario import Target
from adaptive17.open_initial import initial_cl

# Hash the uncompressed JSON so gzip timestamps do not change the identity.
EXPECTED = {
    'audit_576.json.gz':'3e71e2a31edd0342b78bad515251678d77889777f92e8d7adfdd42791e8b56b3',
    'heads48_audit.json.gz':'b4dd69b7779738b5208522859859d3132549b26f41cbd05dcc01a2ef0d6a4d97',
    'raw48_audit.json.gz':'9bc5d7720e9438307060545150dfbdfddbea9aa436f00d8ce3c78856c3b937b2',
    'paired_check.json.gz':'6d608dfbc9c51d7d7a4066e3d0f5e3d2e5b3fad0eb9f26082812bef89e3dff01'}
HEADS=('plan','correction')


def read(path):
    data=gzip.decompress(path.read_bytes())
    check(hashlib.sha256(data).hexdigest()==EXPECTED[path.name],'foreign audit input')
    return json.loads(data)


def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        csvout=csv.DictWriter(f,fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)


def predict(model,head,weights,q):
    mu,sd=pc.feature_scale(model,initial=head=='plan')
    X=((np.array(q['obs'])-mu)/sd)[None,:]
    z=pc.forward([np.array(x) for x in weights],X)[0][0]
    lo,hi=pc.bounds(c.CFG)
    return pc.squash(z,lo,hi) if head=='plan' else np.clip(
        np.array(q['prev'])+pc.squash(z,-pc.DELTA,pc.DELTA),lo,hi)


def replay(s,p,plans,plant):
    """Only until the FIRST changed action. Before then the stored states remain valid.
    Offline reconstruction of recorded pressure is never fed to the learner.
    """
    cfg=c.CFG
    sc=c.scenario('L2',s['case']['scenario']['seed'],cfg)
    check(c.asdict(sc)==s['case']['scenario'] and s['case']['case_id']==p['key'] and
          p['idx']==s['index'] and len(p['req'])==len(p['states'])==4,'wrong trace')
    density=Field(sc,cfg)
    init=np.array(cfg['mission']['initial_state'],float)
    init[:2]+=np.array([sc.dh,sc.dv])
    cl=p['prev'] if p['idx'] else initial_cl(Target(**s['case']['target']))
    check(abs(10*cl-s['decision']['obs'][16])<=1e-12,'previous CL mismatch')
    levels=cfg['actions']
    qmax=cfg['mission']['limits']['dynamic_pressure_pa_max']
    prot=cfg['protection']
    commands={k:[] for k in plans}
    for j,(req,state) in enumerate(zip(p['req'],p['states'])):
        t=req['t']
        check(t==48*p['idx']+12*j,'clock drift')
        x=init if state is None else np.array(state)
        kr=density(x[3])
        q=.5*plant.atm.density(x[0])*kr*x[1]**2
        phase=pc.phase(t,pc.SPEC['phases'])
        for k,u in plans.items():
            capped=pc.cap_q_ratio(u,3,kr,c.Q)
            cmd=law_cl(plant,x,q,capped[phase],qmax,prot['kp'],prot['kg'])+cfg['execution']['kg']*x[2]
            w=u[3+phase]
            ic=nearest_index(levels['cl_levels'],cmd-cl)
            iw=nearest_index(levels['morph_levels'],w)
            code=ic*len(levels['morph_levels'])+iw
            if k=='base':
                check(abs(cmd-req['continuous_cl'])<1e-12 and abs(w-req['continuous_w'])<1e-12
                      and req['action']==code,'baseline replay failed')
            commands[k].append(code)
        cl=np.clip(cl+req['delta_cl'],*levels['cl_clip'])
    return commands


def first(a,b):
    return next((12*i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y),None)


def gradients(h,params,model,examples):
    """Per-task gradients of the original weighted preferred-action loss before projection.
    Compute exact gradients on the last affine layer including saturation and mode weights.
    """
    measured=return_actor._measured(h,examples)
    if not measured:
        return []
    tokens,rows=zip(*measured)
    keys,obs,b,a,lo,hi,adv=zip(*rows)
    b,a,lo,hi,adv=map(np.array,(b,a,lo,hi,adv))
    check(np.all(adv!=0),'zero advantage in training')
    mu,sd=pc.feature_scale(model,initial=h=='plan')
    X=(np.asarray(obs)-mu)/sd
    z,acts=pc.forward([np.asarray(v) for v in params],X)
    start=return_actor._retain(z,lo,hi)
    phi=np.column_stack((acts[-2],np.ones(len(z))))
    mask=np.abs(a-b)>return_actor.SPEC['tolerance']
    counts=Counter(keys)
    mass=np.minimum(1.,np.abs(adv)/return_actor.SPEC['advantage_cap'])/np.array([counts[k]*len(counts) for k in keys])
    weight=mask*(mass/mask.sum(axis=1))[:,None]
    return_actor._select_modes(tokens,adv,a,start,mask,mass,weight)
    target=np.where((adv>0)[:,None],a,b)
    sig=pc.squash(z,0.,1.)
    deriv=(sig>lo)*(sig<hi)*sig*(1.-sig)
    dz=2.*weight*(start-target)*deriv
    features={}
    for k in sorted(counts):
        ix=np.array([x==k for x in keys])
        g=(phi[ix].T@dz[ix]).ravel()
        if np.linalg.norm(g)>1.e-12:
            features[k]=g/np.linalg.norm(g)
    return [dict(head=h,key1=i,key2=j,cosine=float(features[i]@features[j]))
            for i,j in itertools.combinations(features,2)]


def compare(s,probe,model,versions,plant):
    q=s['decision']
    head='plan' if not s['index'] else 'correction'
    base=np.array(q['base'])
    check(s['case']['split']=='fit' and q['base']==q['action'] and
          np.allclose(predict(model,head,model[head+'_head'],q),base,atol=1e-12,rtol=0),
          'wrong collector for paired decision')
    plans={k:predict(model,head,v[head],q) for k,v in versions.items()}
    plans['base']=base
    for t in s['trials']:
        plans[t['trial']]=t['action6']
    codes=replay(s,probe,plans,plant)
    rescued=[]
    for t in s['trials']:
        changed=t['action'][1]
        dt=changed-q['t'] if changed is not None else None
        check(first(codes['base'],codes[t['trial']])==(dt if dt is not None and dt<48 else None),
              'branch differs from actual first request')
        if t['hit']==[False,True]:
            rescued.append(t)
    result=[]
    for k,origin in [('raw','base'),('imitation','base'),('protected','imitation'),
                     ('protected','base'),('screen','base'),('screen','raw')]:
        a=np.array(plans[origin]); b=plans[k]
        check(b.shape==(6,),'bad dimensions')
        rel=first(codes['base'],codes[origin])
        cand=first(codes['base'],codes[k])
        # A shared departure from the reference invalidates subsequent fixed-state comparisons.
        off=first(codes[origin],codes[k])
        valid=rel is None or cand is None or rel!=cand or off==rel
        ratio=None
        if rescued:
            ratio=max(float(np.dot(b-base,d)/np.dot(d,d)) for d in
                      (np.array(t['action6'])-base for t in rescued))
        result.append(dict(case=s['case']['case_id'],head=head,clock=q['t'],before=origin,after=k,
            eligible_compare=valid,changed_48s=off is not None if valid else None,
            first_change_s=off if valid else None,rescuable=bool(rescued),projection_from_collector=ratio,
            exact_measured_rescue=any(np.array_equal(b,t['action6']) for t in rescued)))
    return result

def main(src,prev,dest):
    dest.mkdir(parents=True,exist_ok=True)
    pack=read(src/'audit_576.json.gz')
    evidence=read(prev/'paired_check.json.gz')
    check(pack['experiment']==evidence['identity']['id'],'experiment mismatch')
    protected=read(src/'heads48_audit.json.gz')
    data=read(src/'raw48_audit.json.gz')
    plant=Model(c.CFG)
    compare_rows=[]; cosines=[]; labels=[]; allpairs=[]; changes=[]
    def policy(sha):
        m=c.read(prev/'diagnostic/models'/(sha+'.json'))
        check(pc.verify_policy(m,cfg=c.CFG)['sha256']==sha,'weights')
        return m
    for n,(r,event) in enumerate(zip(pack['rounds'],evidence['history'],strict=True),1):
        tag=str(n)
        check(r['round']=='r%02d'%n and event['generation']==n,'round')
        model=policy(event['collector']); screen=policy(event['screen']['proposal'])
        heads=protected[tag]
        check(heads['imitation']['id']==event['screen']['imitation'] and
              digest(data[tag]['raw'])==event['returns']['retention']['raw'],'head mismatch')
        versions=dict(raw=data[tag]['raw'],imitation=heads['imitation'],protected=heads['protected'],
                      screen={h:screen[h+'_head'] for h in HEADS})
        for h in HEADS:
            hist=event['returns']['updates'][h]
            check(digest(versions['imitation'][h])==hist['before_sha256'] and
                  digest(versions['protected'][h])==hist['after_sha256'],'actor step mismatch')
            inputs=[v for v in r['examples'] if (v['index']==0)==(h=='plan')]
            check(len(inputs)==hist['n'],'missing supervision')
            cosines.extend(dict(round=n,**x) for x in gradients(
                h,versions['imitation'][h],model,inputs))
        for s,p in zip(r['samples'],data[tag]['probes'],strict=True):
            compare_rows.extend(dict(round=n,**row) for row in compare(s,p,model,versions,plant))
            for t in s['trials']:
                req,act=t['action'][1],t['actuation'][1]
                labels.append(dict(round=n,case=t['case_id'],index=s['index'],group=s['group'],
                   trial=t['trial'],base_hit=t['hit'][0],trial_hit=t['hit'][1],
                   advantage=t['G'][1]-t['G'][0],delay_request_s=None if req is None else req-s['index']*48,
                   delay_actuation_s=None if act is None else act-s['index']*48))
        for part in ('admission','screen','train'):
            for t in r[part]:
                check(t['full'],'incomplete pair: handle separately')
                row=dict(round=n,split=part,case=t['case_id'],seed=t['seed'],before=t['hit'][0],
                         after=t['hit'][1],delta_G=t['G'][1]-t['G'][0])
                for k in ['plan','continuous','action','dcl','w','cl','source','target','geometry','actuation','state']:
                    row[k+'_count'],row[k+'_first_s']=t[k]
                if row['state_first_s'] is not None:
                    row['state_first_s']+=3
                for k in ['target_range_km','target_speed_mps']:
                    row[k]=t[k]
                for k in ['dD_km','dV_mps','G','failure_category']:
                    row[k+'_before'],row[k+'_after']=t[k]
                allpairs.append(row)
                if part=='admission' and row['before']!=row['after']:
                    changes.append(row)
    for name,rows in [('head_effect',compare_rows),('gradient_cosines',cosines),
                      ('measured_trials',labels),('pair_stages',allpairs),('flips',changes)]:
        write(dest/(name+'.csv'),rows)
    for part in ('admission','screen','train'):
        records=[x for x in allpairs if x['split']==part]
        print(part,len(records),{k:sum(bool(x[k+'_count']) for x in records) for k in
                            ('continuous','action','dcl','w','cl','geometry','actuation','state')})
    for h in HEADS:
        g=[v['cosine'] for v in cosines if v['head']==h]
        print('pre-projection gradient',h,len(g),sum(x < -1.e-10 for x in g),sum(x>1.e-10 for x in g))
    for origin,cand in sorted({(z['before'],z['after']) for z in compare_rows}):
        items=[x for x in compare_rows if (x['before'],x['after'])==(origin,cand)]
        pos=[v for v in items if v['rescuable']]
        print(origin,'=>',cand,'valid, changed',sum(x['eligible_compare'] for x in items),
              sum(bool(x['changed_48s']) for x in items),'of 17 rescuable',
              sum(bool(x['changed_48s']) for x in pos),'exact',sum(x['exact_measured_rescue'] for x in pos),
              'median best projection from collector',round(float(np.median([v['projection_from_collector'] for v in pos])),6))
    print('input pairs, trials, flips',len(allpairs),len(labels),len(changes))


if __name__=='__main__':
    main(*(Path(p) for p in sys.argv[1:]))
