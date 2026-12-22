"""Match labels to the active artifact, then replay its support checks from logged states only."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[n]='1'
from analyse import *
from scipy.spatial import cKDTree
from scipy.interpolate import PchipInterpolator
ROOT=Path(os.environ['LABEL_SRC'])
sys.path.insert(0,str(ROOT/'src'))
from certified_flight.mission import Mission
from certified_flight.atmosphere import FastAtmosphere
from certified_flight.surrogate import Features,Regressor
from types import SimpleNamespace
def run(small=False):
    assert sys.flags.optimize==0
    cfg=read(P/'meta.json')['chain']
    path=ROOT/cfg['surrogate'];info=read(path.with_suffix('.json'));z=np.load(path,allow_pickle=False)
    f=ROOT/info['label_files'][0]; lib=ROOT/cfg['physical']['snapshot']
    assert sha(f.read_bytes())==info['dataset_sha256']
    assert info['model_sha256']==sha(path.read_bytes())==cfg['model_sha256']
    assert info['snapshot_sha256']==sha((lib/'manifest.json').read_bytes())
    ids=read(lib/'manifest.json')['geometry_ids']
    sub={ids.index(x) for x in read(lib/'generator_candidates.json')['geometry_ids']}
    assert cfg['physical']['candidate_mode']=='all' and len(sub)==96 and len(ids)==2091
    model_cfg=info['surrogate_config']; gate=model_cfg['max_neighbor_distance']
    records=list(map(json.loads,f.read_bytes().splitlines()))
    train=[x for x in records if x['split']=='train' and x['ok']]
    def endpoints(a):
        return {r[p+'_context'][k] for r in a for p in ['pre','post'] for k in ['source','target']}
    seen=endpoints(train);known={(x['post_context']['source'],x['post_context']['target']) for x in train}
    assert seen<=sub
    md=read(REF/'stopped_39759874.json')
    a=REF/md['archive'];assert sha(a.read_bytes())==md['archive_sha256']
    out=dict(source_sha256=info['dataset_sha256'],model=info['model_sha256'],snapshot=info['snapshot_sha256'],
        n=len(ids),candidate_mode=cfg['physical']['candidate_mode'],candidate_file_n=len(sub),
        sample_counts=info['label_counts'],train_geometries=len(seen),usable_geometries=len(endpoints([r for r in records if r['ok']])),
        training_transition_pairs=sum(s!=t for s,t in known),distance_gate=gate)
    with tarfile.open(a) as tf:
        cloud_id=json.loads(tf.extractfile('identity.json').read())
        assert cloud_id['physics']['candidate_geometry_ids']==ids and cloud_id['physics']['runtime']==cfg
        roles=defaultdict(list)
        for m in tf:
            if m.isfile() and '/records/' in m.name:
                role=m.name.split('/')[-3]
                data=json.loads(gzip.decompress(tf.extractfile(m).read()))['data']
                roles[role].append((data['row']['evidence_stats'],[(u['source'],u['target'],u['switches']) for u in data['execution'] if u['committed']]))
    cloud=out['cloud']={}
    for k,records0 in roles.items():
        keys=set();switches=[];missing=0;steps=0;channels=Counter()
        for s,flight in records0:
            channels.update(s['channels']);last=0
            for src,dst,n in flight:
                keys.update([src,dst]);steps+=1;missing+=int(dst not in seen)
                if n!=last:assert n==last+1 and src!=dst;switches.append((src,dst))
                last=n
        cloud[k]=dict(n=len(records0),steps=steps,geometry_count=len(keys),absent_train=[ids[x] for x in sorted(keys-seen)],
            absent96=len(keys-sub),dst_steps_outside_training=missing,switches=len(switches),not_seen_pair=sum(pair not in known for pair in switches),
            channels=channels,physics_attempts=sum(s['physics_attempts'] for s,_ in records0))
    print('cloud',cloud)
    mission=Mission(ROOT,cfg['physical']['mission'])
    atm=FastAtmosphere(mission.model(None).atm)
    initial=mission.data['initial_state']
    zz=np.load(lib/'aerodynamics/p2_grid.npz',allow_pickle=False)
    assert list(zz['geometry_ids'])==ids
    # The four fingerprint angles are grid nodes. Evaluate only those nodes in Mach, no alpha interpolation error.
    knots=[int(np.where(zz['alpha_deg_grid']==a)[0][0]) for a in [-1.,2.,6.,12.]]
    grid=zz['mach_grid']
    tables=np.stack([zz[k][:,:,knots] for k in ('CL','CD_pressure')],axis=-1)
    coef=np.moveaxis(PchipInterpolator(grid,tables,axis=1).c,2,0)
    def vectors(r):
        h,v,g,al,t,cl,frac,rate,src,dst=np.array(r).T
        M=np.array([vv/atm.speed_of_sound(hh) for hh,vv in zip(h,v)])
        slot=np.clip(grid.searchsorted(M,side='right')-1,0,len(grid)-2)
        delta=(M-grid[slot])[:,None,None]
        def finger(x):
            c=coef[x.astype(int),:,slot]
            return ((((c[:,0]*delta+c[:,1])*delta+c[:,2])*delta+c[:,3])/[.1,.03]).reshape(len(x),-1)
        return np.column_stack([(h-40000)/10000,(v-2400)/800,g/.1,al/.1,(1200-t)/1200,cl/.1,frac,rate*8,M/8,finger(src),finger(dst)]),np.column_stack([h,v,g,al,1200-t])
    def geometry(p):return [*p['x'][:3],p['alpha_prev'],p['t'],p['CL_des'],p['fraction'],p['rate'],p['source'],p['target']]
    heads={}
    for head in ['pre','post']:
        X,_=vectors([geometry(r[head+'_context']) for r in train])
        reg=Regressor.from_arrays(z,head+'_')
        err=float(np.max(abs(X-reg.x)))
        print(head,'reconstruction error',err)
        assert err<1e-10
        out[head+'_rebuild_max_abs_error']=err
        heads[head]=(reg,cKDTree(reg.x))
    inputs=defaultdict(list);marks=[];receipt=[];indices=[];depths={};files=sorted((P/'v8'/'B').glob('*.json.gz'))
    if small:files=files[:4]
    else:assert len(files)==120 and (P/'done.json').exists()
    for file in files:
        d=unpack(file.read_bytes())['data'];sc=d['case']['scenario']
        y=initial['x_h_V_gamma_s'].copy();y[0]+=sc['dh'];y[1]+=sc['dv'];al=initial['alpha_rad']
        last=d['start_index']
        for u,s in zip(d['trace'],d['steps'],strict=True):
            assert u['channel']=='FAST_APPROXIMATE'
            same=[*y[:3],al,u['t'],u['cl']]
            src,dst=u['src'],u['dst']
            if u['locked']:pre=[u['f0'],.125,src,dst]
            else:pre=[1.,0.,last,last]
            inputs['pre'].append(same+pre)
            inputs['post'].append(same+[u['f0'],.125 if u['f0']<1 else 0,src,dst])
            marks.append('new_switch' if u['start'] and (src,dst) not in known else 'known_switch' if u['start'] else 'locked' if u['locked'] else 'stable')
            indices.append((d['case']['case_id'],int(sc['seed']),int(u['t']//3)))
            receipt.append(u['M'])
            y=s[2:6];al=u['alpha'][-1];last=dst
    mr=np.array(marks)
    out['local_B']={}
    for head in ['pre','post']:
        X,phys=vectors(inputs[head])
        reg,tree=heads[head]
        nn=tree.query(X,workers=1)[0]/np.sqrt(X.shape[1])
        depths[head]=nn
        pad=np.maximum(np.array([1000,50,.015,.02,30.]),model_cfg['support_padding_fraction']*(reg.upper-reg.lower))
        outside=((phys<reg.lower-pad)|(phys>reg.upper+pad)).any(1)
        # Compare each sampled implementation point to the package's own test.
        for j in range(0,len(X),100):
            dg=reg.coverage(X[j],phys[j],model_cfg)
            assert abs(nn[j]-dg['nearest_distance'])<1e-10 and dg['supported']==bool(nn[j]<=gate and not outside[j])
        if head=='pre':
            vals=[]
            for i in range(0,len(X),200):
                xb=X[i:i+200]
                vals.extend(8*xb[:,8]+reg.predict(xb)[:,0])
            err=float(np.max(abs(np.array(vals)-receipt)))
            print('predicted pre vs actual receipt',err)
            assert err<1e-8
            out['pre_mach_replay_max_abs_error']=err
        for group in ('all','new_switch','known_switch','locked','stable'):
            sel=np.ones(len(X),bool) if group=='all' else mr==group
            if not sel.any():continue
            d=nn[sel]
            out['local_B'][head+'_'+group]=dict(n=len(d),median=float(np.median(d)),p95=float(np.quantile(d,.95)),max=float(d.max()),
              outside_bounds=int(outside[sel].sum()),beyond_distance=int((d>gate).sum()),outside=int(((d>gate)|outside[sel]).sum()))
    print(out['local_B']['pre_all'],out['local_B']['post_all'])
    if small:return
    assert cloud['frozen_v8']['not_seen_pair']==out['local_B']['post_new_switch']['n']
    assert cloud['frozen_v8']['switches']==out['local_B']['post_new_switch']['n']+out['local_B']['post_known_switch']['n']
    np.savez_compressed(HOME/'local_support.npz',case=np.array([a[0] for a in indices]),seed=np.array([a[1] for a in indices]),step=np.array([a[2] for a in indices]),group=mr,pre=depths['pre'],post=depths['post'])
    (HOME/'proxy_coverage.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':run('--check-only' in sys.argv)
