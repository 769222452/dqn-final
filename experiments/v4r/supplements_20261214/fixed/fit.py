"""Preserve R0, later student rollouts, and all repeat-visit labels for one fixed fit."""
from batches import *
import io

def rname(i):return 'round_%02d'%i
def dname(i):return 'development_v%02d'%i
def model_path(root,i):return root/('fixed_policy_v%02d.json'%i)
def inputs(root,exid,n):
    history=[]
    for i in range(n):
        folder=root/rname(i)
        manifest=read(folder/'binding.json')
        check(manifest['experiment']==exid and manifest['mode']==LABEL,'training batch identity')
        idx=read(folder/'index.json')
        check(idx['binding']==content_hash({k:v for k,v in manifest.items() if k!='binding'}),'index binding')
        history.append(dict(seeds=P['training_seed_ranges']['17'],round=i,actor=manifest['actor'],
                            binding=idx['binding'],index_sha256=file_sha256(folder/'index.json')))
    return dict(plan_data=history,id=content_hash(history),fit_seed=SEED,repeated_scenarios=True,
                geometry_lock=LOCK,experiment=exid,teacher=teacher_model()['sha256'],
                label_contract=dict(schema=P['label_contract'],fit_mode='use_validated_executable_training_targets'))
def load_fixed(path,exid,expected):
    wrapper=read(path)
    check(wrapper['schema']=='v4r-fixed-dagger/1' and wrapper['geometry']==LOCK and wrapper['experiment']==exid,'wrong adapter')
    m=pc.verify_policy(wrapper['inner'],cfg=CFG)
    check(m['fit_identity']==expected and m['certifier_q_margin']==Q and m['seed']==SEED and
          m['hidden']==pc.HIDDEN and m['training']==pc.TRAIN and m['drag_model']['sha256']==teacher_model()['sha256'],'fit identity')
    return m
class Aggregate:
    def __init__(self):
        self.samples=[];self.groups=[];self.st=[];self.targets=[];self.indices=[];self.short=[];self.probe=None
    def add(self,root,i,seq,cohort):
        folder=root/rname(i)
        manifest=read(folder/'binding.json')
        index=[];first=[];later=[]
        for j,(r,c) in enumerate(zip(seq,cohort)):
            k=c['case_id']
            d,h=payload(folder/'records'/(k+'.json.gz'),c,LABEL,manifest['binding'],manifest['actor'])
            check(h==r['record_sha256'] and d['row']=={f:v for f,v in r.items() if f!='record_sha256'},'sample mismatch')
            z=d['labels']
            st=np.array([e[3] for e in z],dtype=str)
            index.append(dict(case=k,n_plans=len(z),label_status_counts=dict(Counter(st.tolist()))))
            if len(z)<2:
                self.short.append((i,k));continue
            obs=np.array([e[0] for e in z],float)
            self.samples.append(('r%d_%s'%(i,k),obs,np.array([e[1] for e in z],float)))
            self.groups.append(k.rsplit('_',1)[0]);self.st.append(st)
            self.targets.append(np.array([e[2] for e in z],float))
            if i==0 and j<128:first.append(obs[:1]);later.append(obs[1:])
        check(len(index)==len(cohort)==len(seq),'short collection')
        self.indices.append(dict(flights=index))
        if i==0:
            self.probe={'first':np.concatenate(first),'later':np.concatenate(later)}
            path=root/'fixed_training_probe.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as p:
                    check(all(np.array_equal(p[k],a) for k,a in self.probe.items()),'probe changed')
            else:
                stream=io.BytesIO();np.savez_compressed(stream,**self.probe);atom(path,stream.getvalue())
    def fit(self,root,exid,n):
        fit=inputs(root,exid,n)
        path=model_path(root,n)
        if not path.exists():
            m=pc.fit_policy(self.samples,teacher_model(),certifier_q_margin=Q,hidden=pc.HIDDEN,seed=SEED,
                     fit_identity=fit,scenario_groups=self.groups,label_statuses=self.st,training_targets=self.targets)
            pc.verify_policy(m,cfg=CFG)
            pc.policy_fit_counts(m,self.indices)
            save(path,dict(schema='v4r-fixed-dagger/1',geometry=LOCK,experiment=exid,
                           deployment='fixed.locked.Student with morph=False and zero executed morph plan',inner=m))
        m=load_fixed(path,exid,fit)
        expected=np.unique(self.groups)
        fold=sorted(np.random.default_rng(SEED).choice(expected,round(.25*len(expected)),replace=False).tolist())
        check(fold==m['holdout_scenarios'] and len(expected)==400,'internal split')
        return m,pc.policy_fit_counts(m,self.indices)

def metrics(root,exid,agg,i,previous,current,counts,train_rows,dev_rows):
    n=i+1
    holdout_ok=current['holdout_scenarios']==(previous or current)['holdout_scenarios']
    check(holdout_ok,'holdout fold changed between generations')
    diff=1. if previous is None else base.policy_difference(previous,current,agg.probe)
    active_delta=1. if previous is None else float(np.mean([np.mean(np.abs(
        base.head_output(previous,head,agg.probe[group])[:,:3]-base.head_output(current,head,agg.probe[group])[:,:3]))
        for head,group in [('plan_head','first'),('correction_head','later')]]))
    hits=sum(r['hit'] for r in dev_rows)
    return dict(seed=SEED,generation=n,round='R%d'%i,experiment=exid,training_error=base.policy_mse(current,'train_rmse'),
            internal_validation_error=base.policy_mse(current,'holdout_rmse'),
            development_cases=len(dev_rows),development_hits=hits,development_hit_rate=hits/len(dev_rows),
            development_mean_G=float(np.mean([r['G'] for r in dev_rows])),
            development_categories=dict(Counter(r['failure_category'] for r in dev_rows)),
            collection_categories=dict(Counter(r['failure_category'] for r in train_rows)),collection_hits=sum(r['hit'] for r in train_rows),
            collection_cases=len(train_rows),collection_actor='student' if previous else 'teacher',
            collection_label_counts=dict(sum([Counter(x['label_status_counts']) for x in agg.indices[-1]['flights']],Counter())),
            collection_skipped_short=sum(x['n_plans']<2 for x in agg.indices[-1]['flights']),
            fit_counts=counts,normalized_policy_difference=diff,active_policy_difference=active_delta,
            model_sha256=current['sha256'],file_sha256=file_sha256(model_path(root,n)),
            collection_sha256=file_sha256(root/rname(i)/'index.json'),development_sha256=file_sha256(root/dname(n)/'index.json'),
            probe_sha256=file_sha256(root/'fixed_training_probe.npz'),
            collected_worker_seconds=sum(r['wall_s'] for r in train_rows),dev_worker_seconds=sum(r['wall_s'] for r in dev_rows))
def decision(hist):return assess(hist,P['convergence'],P['minimum_generations'],P['maximum_generations'])
def choose(hist):
    return max(hist,key=lambda r:(r['development_hits'],r['development_mean_G'],-r['generation']))
