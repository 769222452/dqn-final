"""Small, deterministic post-hoc check against the real full-candidate OCP at logged v8 states."""
from inner import *
from batch import writeonce
from multiprocessing import get_context
from certified_flight.distill import Teacher
from certified_flight.ocp import OracleController
from certified_flight.corrector import audit_controls
from certified_flight.surrogate import OracleRequired
from certified_flight.aero import DomainExit
import yaml
D=OUT/'ocp48'
def plan():
    src=OUT/'paired'
    require((src/'done.json').exists(),'batch pending')
    meta=raw(src/'meta.json')
    require(meta['chain']==rt and meta['policy']==cp.V8,'identity')
    with np.load(OUT/'local_support.npz',allow_pickle=False) as z:
        i,steps,s,group,pre,post=[z[k] for k in ['case','step','seed','group','pre','post']]
    require(len(i)==48000 and len(set(s))==60,'incomplete B')
    init=yaml.safe_load((ROOT/rt['physical']['mission']).read_text(encoding='utf8'))['initial_state']
    levels=np.maximum(pre,post)
    rng=np.random.default_rng(20261222);used=set();selected=[]
    # Tail first, then sample without replacement on distinct remaining L2 fields.
    for key in ('far','new_switch','locked','stable'):
        order=np.argsort(-levels,kind='stable') if key=='far' else rng.permutation(np.flatnonzero(group==key))
        count=0
        for j in order:
            seed=int(s[j])
            if seed in used:continue
            case=str(i[j]);step=int(steps[j])
            blob=src/'v8'/'B'/(case+'.json.gz');b=blob.read_bytes()
            r=json.loads(gzip.decompress(b));d=r['data']
            require(sha(pack(d))==r['sha256'] and r['identity']==sha((src/'meta.json').read_bytes()),'damaged receipt')
            sc=d['case']['scenario'];require(sc['seed']==seed,'scenario')
            tr=d['trace'][step]
            if step==0:
                x=init['x_h_V_gamma_s'].copy();x[0]+=sc['dh'];x[1]+=sc['dv'];alpha=init['alpha_rad']
                last=d['start_index']
            else:
                x=d['steps'][step-1][2:6];alpha=d['trace'][step-1]['alpha'][-1];last=d['trace'][step-1]['dst']
            c=dict(x=x,alpha_prev=alpha,t=tr['t'],CL_des=tr['cl'],CD_des=None,CL_raw=d['execution'][step]['certified_cl'],
                fraction=tr['f0'] if tr['locked'] else 1.,rate=.125 if tr['locked'] else 0.,
                source=tr['src'] if tr['locked'] else last,target=last)
            if tr['w'] is not None:c['morph_level']=tr['w']
            selected.append(dict(id=len(selected),field=seed,group=key,actual_group=str(group[j]),case_id=case,step=step,ref_sha=sha(b),
                                pre_dist=float(pre[j]),post_dist=float(post[j]),context=c,logged=tr))
            used.add(seed);count+=1
            if count==12:break
        require(count==12,'not enough distinct fields')
    require(len(used)==len(selected)==48,'selection')
    m=dict(seed=20261222,protocol='One sample per field, 12 highest maximum distances on distinct fields then 12 random transitions absent in training, 12 locked and 12 stable on unused fields. 6 local workers. No replacement or training. Failure stays in denominator. Compare using same post context and record whether actual geometry differs.',
           cfg=rt,source=meta['upstream'],script=sha(Path(__file__).read_bytes()),batch=sha((src/'meta.json').read_bytes()),items=selected)
    writeonce(D/'plan.json',pack(m))
    return m
def test(obj):
    q,identity=obj
    path=D/(f"point_{q['id']:02d}.json")
    if path.exists():
        a=raw(path)
        require(a['identity']==identity and a['id']==q['id'],'stale')
        return a['status']
    sim,_=install('A')
    require(sim.oracle_enabled and len(sim.db.candidates)==2091 and sim.lookahead_guard is None,'full oracle')
    shadow=SimpleNamespace(db=sim.db,contract=sim.control_contract,duration=8.)
    model=sim.controller
    c=dict(q['context'],control_contract=sim.control_contract)
    tr=q['logged']
    pred,diag=model.predict(c,'pre')
    post,g=Teacher.post_context(shadow,c,pred[0])
    require(abs(float(pred[0])-tr['M'])<1e-8 and abs(diag['nearest_distance']-q['pre_dist'])<1e-8,'planned Mach')
    require(post['source']==tr['src'] and post['target']==tr['dst'] and post['fraction']==tr['f0'] and g['geometry_index']==tr['picked'],'context')
    al,pdiag=model.predict(post,'post')
    require(abs(pdiag['nearest_distance']-q['post_dist'])<1e-8,'post support')
    receipt=dict(solver_calls={'pre':0,'post':0},phases={})
    oracle=OracleController(sim.oracle,receipt)
    out=dict(id=q['id'],identity=identity,status='PENDING',pre_proxy=float(pred[0]),post_proxy_context=post,post_proxy=al.tolist(),oracle=receipt)
    t=time.perf_counter()
    try:
        m,_=oracle.predict(c,'pre')
        out.update(pre_oracle=float(m[0]),mach_err=float(pred[0]-m[0]))
        teacher_post,ch=Teacher.post_context(shadow,c,m[0])
        out.update(post_oracle_context=teacher_post,same_pick=ch['geometry_index']==tr['picked'],
                   same_executed_geometry=all(post[f]==teacher_post[f] for f in ['source','target','fraction','rate']),
                   oracle_picked=ch['geometry_index'])
        at,_=oracle.predict(teacher_post,'post')
        out.update(status='SOLVED',oracle_s=time.perf_counter()-t,post_oracle=at.tolist(),
                   actual_error_deg=np.rad2deg(np.asarray(tr['alpha'])-at).tolist())
    except (OracleRequired,DomainExit) as err:
        out.update(status=getattr(err,'reason','DOMAIN_EXIT'),stage=getattr(err,'head','generator'),oracle_s=time.perf_counter()-t)
    if out['status']=='SOLVED':
        try:
            rawalpha,dc=model.predict(teacher_post,'post')
            audit=audit_controls(sim.ocp.plant,teacher_post,rawalpha)
            out.update(same_input_raw=rawalpha.tolist(),same_input_dist=dc['nearest_distance'],
                       raw_error_deg=np.rad2deg(rawalpha-at).tolist(),raw_audit=bool(audit['valid']))
            cor=sim.post_corrector.correct(teacher_post,rawalpha)
            out['correction']=cor.status
            if cor.accepted:
                au=audit_controls(sim.ocp.plant,teacher_post,cor.alpha)
                out.update(corrected_error_deg=np.rad2deg(cor.alpha-at).tolist(),corrected_audit=bool(au['valid']))
        except (OracleRequired,DomainExit) as err:
            out.update(model_refusal=getattr(err,'reason','DOMAIN_EXIT'))
    writeonce(path,pack(out))
    return out['status']
def main():
    require(subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD']).decode().strip()=='dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd','source')
    meta=plan();mid=sha(pack(meta));print('frozen plan',mid,flush=True)
    if '--plan' in sys.argv:return
    tasks=[(q,mid) for q in meta['items']]
    with ProcessPoolExecutor(max_workers=6,mp_context=get_context('spawn')) as pool:
        fut=[pool.submit(test,q) for q in tasks]
        tally=Counter()
        for j,f in enumerate(as_completed(fut)):
            tally[f.result()]+=1
            if j%8==7:print(j+1,dict(tally),flush=True)
    require(sum(tally.values())==48,'missing')
    writeonce(D/'done.json',pack(dict(identity=mid,tally=tally,files={p.name:sha(p.read_bytes()) for p in sorted(D.glob('point_*.json'))})))
if __name__=='__main__':main()
