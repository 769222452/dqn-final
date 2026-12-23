"""Explicit full-study entry. 'check' never dispatches a simulation."""
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from .contract import (BASE, ROOT, SPEC, WORKERS, cases, claim, templates, identity, save,
                       c, check, np, digest, file_sha256, metrics, gate, search, shifted,
                       admission_summary)
from . import space, learn, report, flights

B=SPEC['budgets']

def hashes(root):
    return {f.relative_to(root).as_posix():file_sha256(f) for f in sorted(root.rglob('*'))
            if f.is_file() and f.name not in ('lock','STOP','complete.json') and not f.name.startswith('.publish-')}

def seal():
    check(SPEC['no_growth']==(None if space.CENTER_ONLY else space.NO_GROWTH)
          and SPEC['round_limit']==space.LIMIT, 'stop rule drift')
    fixed=cases(space.independent(),0,'final')
    check(len(fixed)==B['cells']*B['independent_per_cell'],'independent sample count')
    claim(fixed,set())
    save(ROOT/'sealed.json',fixed)
    meta=identity(file_sha256(ROOT/'sealed.json'))
    save(ROOT/'identity.json',meta)
    save(ROOT/'initial_state.json',space.initialize())
    print('READY',meta['id'],meta['independent_manifest'],flush=True)
    return meta

def cells(state):
    table=state['cells']
    known=sorted(z for z,d in table.items() if d['witnesses']>0)
    good=sorted(z for z,d in table.items() if d['status']=='MASTERED')
    stable={z for z,d in table.items() if d['core'] or d['ever_mastered'] or z in good}
    return known,good,stable

class Study:
    def __init__(self,meta,pool):
        self.key=meta['id']
        self.seal=meta['independent_manifest']
        self.pool=pool
        self.registry=set()
        self.history=[]
        self.trajectory=[]
        self.total=0
        self.state=space.initialize()
        self.incumbent=None
        self.models={}
        self.stop=None

    def sample(self,draws,g,split):
        v=cases(draws,g,split)
        claim(v,self.registry)
        save(ROOT/'targets'/f'{g:02d}_{split}.json',v)
        return v

    def fly(self,tag,points,models,collect=False):
        self.total+=len(points)*len(models)
        check(self.total<=B['total'],'flight limit reached before a complete comparison')
        return flights.phase(self.pool,self.key,tag,points,models,collect)

    def collect(self,g):
        points=[]
        for split in ['fit','hold']:
            draws=space.propose(self.state,g,B[split],split)
            points.extend(self.sample(draws,g,split))
        actors={'teacher':None}
        if g:actors['student']=self.incumbent
        result=self.fly(f'g{g:02d}_collect',points,actors,True)
        paired=[dict(p,teacher=result['teacher'][j],student=result['student'][j] if g else None)
                for j,p in enumerate(points)]
        self.trajectory.extend(paired)
        train=[p for p in paired if p['split']=='fit']
        self.state=space.advance(self.state,g,train,self.incumbent['sha256'] if g else None)
        return [p['cell'] for p in train]

    def fit(self,g):
        # An interrupted fit never publishes a partial candidate. Resume uses the exact parent and records.
        hp=ROOT/'fits'/f'g{g:02d}.json'
        parent=self.incumbent['sha256'] if g else None
        training=[file_sha256(ROOT/'packets'/f'g{i:02d}_collect'/'receipt.json') for i in range(g+1)]
        binding=digest(dict(experiment=self.key,training=training,generation=g,parent=parent))
        if hp.exists():
            d=c.read(hp)
            check(d['binding']==binding and d['digest']==digest(d['diagnostics']),'fit receipt changed')
            candidate=flights.model(d['diagnostics']['policy'])
        else:
            t=time.monotonic()
            candidate,detail=learn.fit(self.trajectory,self.incumbent,g,self.key)
            check(flights.publish_model(candidate)==detail['policy'],'fit identity')
            save(hp,dict(binding=binding,diagnostics=detail,digest=digest(detail),seconds=time.monotonic()-t))
        meta=candidate['fit_identity']
        check(meta['parent']==parent and meta['experiment']==self.key and meta['generation']==g,'broken chain')
        return candidate

    def decide(self,g,candidate,focus,stage,started,count):
        p=space.propose(self.state,g,B['admit'],'admit',focus=focus)
        checks=self.sample(p,g,'admit')
        # Freeze the assignment before observing any admission outcome.
        admission=admission_summary(checks,self.state)
        save(ROOT/'targets'/f'{g:02d}_strata.json',admission)
        parent=self.incumbent['sha256'] if self.incumbent is not None else None
        actors={'candidate':candidate}
        if self.incumbent is not None:actors['parent']=self.incumbent
        raw=self.fly(f'g{g:02d}_admit',checks,actors)
        rows={k:[x['row'] for x in v] for k,v in raw.items()}
        known,good,stable=cells(self.state)
        if self.incumbent is None:
            decision=dict(accepted=True,reasons=['INITIAL_BC'],candidate_metrics=metrics(rows['candidate']),
                          parent_metrics=None,admission=admission)
        else:
            decision=gate(checks,rows['parent'],rows['candidate'],self.state)
            check(decision['admission']==admission,'admission plan changed')
        if decision['accepted']:self.incumbent=candidate
        if stage=='ARS':
            # Reward search has no fit collection. Reference the last original
            # map, without publishing a new observation for either ARS actor.
            plot=self.history[-1]['map_sha256']
            observations=None
        else:
            check(self.state['policy_hash']==parent,'collection actor drift')
            self.state=space.after_admission(self.state,self.incumbent['sha256'])
            observations=self.state['history'][-1]
            save(ROOT/'state'/f'g{g:02d}.json',self.state)
            plot=report.snapshot(ROOT,g,self.state)
        file=ROOT/'decisions'/f'g{g:02d}.json'
        elapsed=c.read(file)['seconds'] if file.exists() else time.monotonic()-started
        h=dict(decision,generation=g,stage=stage,experiment=self.key,model=self.incumbent['sha256'],
               candidate=candidate['sha256'],flights=self.total-count,seconds=elapsed,
               parent=parent,collector=parent if stage!='ARS' else None,observations=observations,
               map_generation=self.state['generation'],map_policy=self.state['policy_hash'],
               map_sha256=plot,mastered=good,witnessed=known,grid=digest(self.state),
               stop_reason=('ROUND_LIMIT' if space.CENTER_ONLY and g==SPEC['round_limit']
                            else self.stop if stage=='ARS' else None),admission_set=digest(checks))
        save(file,h)
        self.history.append(h)
        print('DECISION',g,stage,h['accepted'],h['reasons'],h['candidate_metrics']['hits'],
              h['candidate_metrics']['n'],'witnessed',len(known),'mastered',len(good),flush=True)

    def generations(self):
        for g in range(SPEC['round_limit']+1):
            start,n=time.monotonic(),self.total
            focus=self.collect(g)
            candidate=self.fit(g)
            self.decide(g,candidate,focus,'DAgger' if g else 'BC',start,n)
            if g==0:self.models['bc']=candidate
            if self.state['stop']:
                self.stop='ROUND_LIMIT' if g==SPEC['round_limit'] else 'NO_NEW_COVERAGE_AFTER_GLOBAL_PASS'
                break
        check(self.stop and self.incumbent and self.history[-1]['generation']>0,'invalid stopping state')
        self.models['dagger']=self.incumbent
        save(ROOT/'dagger_frozen.json',dict(key=self.key,reason=self.stop,model=self.incumbent['sha256'],
                                            gate_history=digest(self.history)))
        self.trajectory.clear()

    def rewards(self):
        check(not space.CENTER_ONLY, 'ARS disabled in center')
        start,n=time.monotonic(),self.total
        parent=self.incumbent
        rng=np.random.default_rng(SPEC['search_seed'])
        theta=[0.]*6
        count=SPEC['ars']['rounds']
        batch=B['search_batch']
        points=self.sample(space.propose(self.state,13,batch*count,'fit'),13,'search')
        for i in range(count):
            b=dict(number=i+1,z=rng.normal(size=(4,6)).tolist())
            group=points[i*batch:(i+1)*batch]
            roles=search.roles(b,theta)
            roles.update(current=theta)
            models={k:shifted(parent,q,self.key) for k,q in roles.items()}
            results=self.fly(f'ars_{i+1}',group,models)
            scores={}
            for role,arr in results.items():
                result=metrics([x['row'] for x in arr])
                scores[role]=dict(result,weighted_G=result['mean_G'],model=models[role]['sha256'])
            proposal=search.update(b,theta,scores)
            save(ROOT/'ars'/f'round{i+1}.json',dict(batch=b,scores=scores,models=roles,proposal=proposal,
                                                    parent=parent['sha256'],experiment=self.key))
            theta=proposal['theta']
        candidate=shifted(parent,theta,self.key)
        self.decide(13,candidate,[p['cell'] for p in points],'ARS',start,n)
        if self.history[-1]['accepted']:self.models['ars']=self.incumbent
        self.freeze()

    def freeze(self):
        if space.CENTER_ONLY:
            check(self.stop=='ROUND_LIMIT' and self.history[-1]['stage']=='DAgger'
                  and self.history[-1]['generation']==SPEC['round_limit']
                  and set(self.models)=={'bc','dagger'},'incomplete center training')
        self.models.update(templates())
        frozen=dict(key=self.key,applied=self.incumbent['sha256'],models={m:p['sha256']for m,p in self.models.items()},
                    teacher_sha=c.teacher_model()['sha256'],original_independent_sha=self.seal,
                    decisions=digest(self.history))
        save(ROOT/'history.json',self.history)
        save(ROOT/'frozen.json',frozen)
        print('FROZEN',frozen['applied'],flush=True)

    def evaluate(self):
        h=self.history[-1]
        frozen=c.read(ROOT/'frozen.json')
        report.check_history(ROOT,self.key,self.history,frozen)
        check(frozen['applied']==self.incumbent['sha256'] and
              frozen['models']=={m:p['sha256'] for m,p in self.models.items()},'strategy not frozen')
        draws=space.confirmation(self.state,n_per_cell=B['refresh_per_cell'])
        points=self.sample(draws,13,'refresh')
        check(len(points)==B['refresh_per_cell']*len(h['witnessed']),'confirmation budget')
        actual=self.fly('refresh',points,{'frozen':self.incumbent})['frozen'] if points else []
        self.state=space.refresh(self.state,[dict(x,student=r)for x,r in zip(points,actual,strict=True)],
                                 self.incumbent['sha256'])
        save(ROOT/'refresh.json',self.state)
        check(file_sha256(ROOT/'sealed.json')==self.seal==frozen['original_independent_sha'],'sealed panel')
        independent=c.read(ROOT/'sealed.json')
        claim(independent,self.registry)
        # Selection is closed. All baselines share the same final panel and execution chain.
        rows=self.fly('independent',independent,dict(teacher=None,**self.models))
        final=[dict(cell=p['cell'],case=p['case'],method=m,row=r['row']) for m,arr in rows.items()
               for p,r in zip(independent,arr,strict=True)]
        check(sum(c.read(f)['n']for f in (ROOT/'packets').glob('*/receipt.json'))==self.total,'flight inventory')
        report.write(ROOT,self.key,self.history,self.state,final,self.total)
        print('EVALUATED',len(final),self.total,flush=True)

def main(mode):
    check(mode in ('check','run','verify'),'command')
    if mode=='verify':
        receipt=c.read(ROOT/'complete.json')
        check(receipt['files']==hashes(ROOT) and receipt['experiment']==c.read(ROOT/'identity.json')['id'],
              'completed archive changed')
        frozen=c.read(ROOT/'frozen.json')
        final=flights.archived_panel(ROOT,frozen)
        report.write(ROOT,receipt['experiment'],c.read(ROOT/'history.json'),c.read(ROOT/'refresh.json'),
                     final,receipt['flights'],verify_only=True)
        print('VERIFIED',receipt['flights'])
        return
    meta=seal()
    if mode=='check':return
    check(os.environ.get('SLURM_CPUS_PER_TASK')==str(WORKERS) and len(os.sched_getaffinity(0))>=WORKERS,
          'wrong allocation')
    check(not (ROOT/'complete.json').exists() and not (ROOT/'STOP').exists(),'done or stopped')
    job=os.environ['SLURM_JOB_ID']
    save(ROOT/'jobs'/f'{job}.json',dict(job=job,experiment=meta['id'],affinity=sorted(os.sched_getaffinity(0))))
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn'),initializer=flights.init)as pool:
        study=Study(meta,pool)
        study.generations()
        if space.CENTER_ONLY:
            study.freeze()
        else:
            study.rewards()
        study.evaluate()
    save(ROOT/'complete.json',dict(experiment=meta['id'],flights=study.total,job=job,files=hashes(ROOT)))
    print('COMPLETE',study.total,meta['id'],flush=True)

if __name__=='__main__':
    import fcntl
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main(sys.argv[1])
        except BaseException:
            c.atom(ROOT/'errors'/('stop_'+str(time.time_ns())+'.log'),traceback.format_exc().encode())
            raise
