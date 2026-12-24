"""Single-seed rollout curriculum anchored at the selected sequential center network."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import os
import sys
import time
import traceback

from . import contract as t, learn, flights, curriculum_design as plan
from . import curriculum_source as source, curriculum_report as report
from .contract import ROOT, c, ca, check, digest, file_sha256
from .run import hashes
from .sequential import publish, outcome, update
from .sequential_design import archive


def seal(mode):
    panel=plan.sample(plan.depths(plan.LIMIT),0,'evaluation')
    t.claim(panel,set())
    env=ca.json_value(t.identity(digest(panel),workers=plan.WORKERS))
    check(env['runtime']['workers']==env['design']['workers']==plan.WORKERS,'runtime allocation mismatch')
    body=dict(schema='adaptive17/continuation11/1',design=plan.SPEC,environment=env,
              source=source.SEQ_ID,source_complete=source.COMPLETE,start=source.MODEL,panel_sha=digest(panel))
    info=dict(body,id=digest(body))
    publish('identity.json',info,mode!='check')
    publish('panels.json',panel,mode!='check')
    return info,panel


class Curriculum:
    def __init__(self,info,panel,inputs,*,verify=False):
        self.key=info['id']
        self.panel=panel
        self.start,self.trajectory,self.registry=inputs
        self.latest=self.champion=self.start
        self.verify=verify
        self.pool=None
        self.history=[]
        self.depths=plan.depths()
        self.total=0
        self.training=[]
        self.collectors={str(i):next(p['student']['row']['controller']['policy_sha256']
                         for p in self.trajectory if p['generation']==i) for i in range(1,12)}
        check(self.start['sha256']==info['start']==source.MODEL and len(self.trajectory)==2304
              and len(self.registry)==11712 and digest(panel)==info['panel_sha'],'missing prior study')
        t.claim(panel,self.registry)

    def save(self,name,obj):
        publish(name,obj,self.verify)

    def fly(self,tag,points,models,collect=False):
        self.total+=len(points)*len(models)
        check(self.total<=plan.MAX_FLIGHTS,'invalid flight budget')
        if self.verify:
            return archive(ROOT,tag,self.key,points,models,collect)
        return flights.phase(self.pool,self.key,tag,points,models,collect)

    def draw(self,r,split,groups=None):
        points=plan.sample(self.depths,r,split,groups)
        t.claim(points,self.registry)
        self.save(f'targets/r{r:02d}_{split}.json',points)
        return points

    def collect(self,r):
        g=plan.ORIGIN+r
        fit=self.draw(r,'fit')
        points=fit+self.draw(r,'hold')
        tag=f'r{r:02d}_collect'
        self.collectors[str(g)]=self.latest['sha256']
        raw=self.fly(tag,points,dict(teacher=None,student=self.latest),True)
        self.training.append(file_sha256(ROOT/'packets'/tag/'receipt.json'))
        self.trajectory.extend(dict(p,teacher=a,student=b)
            for p,a,b in zip(points,raw['teacher'],raw['student'],strict=True))
        # Only actual fit trajectories of the retained actor establish mastery.
        # When roles coincide, its student flight already supplies that exact result.
        refs={k:v[:len(fit)] for k,v in raw.items()}
        if self.champion['sha256']==self.latest['sha256']:
            refs['retained']=refs['student']
        else:
            refs.update(self.fly(f'r{r:02d}_retained',fit,dict(retained=self.champion)))
        snapshot=plan.observe(self.depths,r,fit,refs,self.history,self.champion['sha256'])
        self.save(f'progress/r{r:02d}.json',snapshot)
        print('PROGRESSION',r,snapshot['depths'],'next',snapshot['next_depths'],
              'fit', {k:(v['hits'],v['n']) for k,v in snapshot['fit_metrics'].items()},flush=True)
        return snapshot,t.metrics([x['row'] for x in raw['student']])

    def fit(self,r):
        parent=self.latest
        g=plan.ORIGIN+r
        old=parent['fit_identity']
        check(old['generation']==g-1 and old['experiment']==(source.SEQ_ID if r==1 else self.key)
              and len(self.training)==r and not old.get('pooled_diagnostic'),'wrong training lineage')
        name=f'fits/r{r:02d}.json'
        binding=digest(dict(experiment=self.key,generation=g,source=source.COMPLETE,
                            training=self.training,parent=parent['sha256']))
        if self.verify or (ROOT/name).exists():
            fit=c.read(ROOT/name)
            d=fit['diagnostics']
            check(fit['binding']==binding and fit['digest']==digest(d),'incompatible training record')
            candidate=flights.model(d['policy'])
        else:
            start=time.monotonic()
            candidate,d=learn.fit(self.trajectory,parent,g,self.key,
                import_center=(source.SEQ_ID,source.MODEL) if r==1 else None)
            check(flights.publish_model(candidate)==d['policy'],'candidate hash')
            self.save(name,dict(binding=binding,diagnostics=d,digest=digest(d),seconds=time.monotonic()-start))
        meta=candidate['fit_identity']
        check(meta==d['identity'] and meta['generation']==g and meta['experiment']==self.key
              and meta['parent']==parent['sha256'] and not meta.get('pooled_diagnostic')
              and meta['plan_data'][:-1]==old['plan_data'] and len(meta['plan_data'])==g+1
              and meta.get('imported_experiment')==(source.SEQ_ID if r==1 else None)
              and d['collectors']==self.collectors and candidate['n_flights']==192*(g+1),
              'fit lineage or history drift')
        return candidate

    def advance(self,r):
        n=self.total
        collector=self.latest['sha256']
        before=self.champion['sha256']
        snapshot,stats=self.collect(r)
        points=self.draw(r,'admit',snapshot['groups'])
        admission=plan.admission(snapshot,r,points)
        self.save(f'targets/r{r:02d}_assignment.json',admission)
        candidate=self.fit(r)
        rows=outcome(self.fly(f'r{r:02d}_admit',points,dict(parent=self.champion,candidate=candidate)))
        gate=t._paired_gate(points,rows['parent'],rows['candidate'],admission)
        self.latest,self.champion=update(self.champion,candidate,gate)
        item=dict(snapshot,generation=r,fit_generation=plan.ORIGIN+r,collector=collector,
                  champion_before=before,candidate=candidate['sha256'],champion_after=self.champion['sha256'],
                  gate=gate,collector_metrics=stats,new_flights=self.total-n)
        self.save(f'decisions/r{r:02d}.json',item)
        self.history.append(item)
        self.depths=snapshot['next_depths'].copy()
        print('DECISION',r,gate['accepted'],gate['parent_metrics']['hits'],
              gate['candidate_metrics']['hits'],gate['reasons'],flush=True)

    def execute(self):
        for r in range(1,plan.ROUNDS+1):
            self.advance(r)
        self.trajectory.clear()
        models=dict(start=self.start,champion=self.champion,latest=self.latest,teacher=None)
        self.save('history.json',self.history)
        selected=dict(experiment=self.key,history_sha=digest(self.history),depths=self.depths,
                      applied=self.champion['sha256'],accepted=[e['generation'] for e in self.history
                                                               if e['gate']['accepted']])
        self.save('selected.json',selected)
        frozen=dict(selected,models={k:v['sha256'] if v else None for k,v in models.items()},
                    panel_sha=digest(self.panel),teacher_sha=c.teacher_model()['sha256'])
        self.save('frozen.json',frozen)
        print('FROZEN',selected,flush=True)
        rows=outcome(self.fly('evaluation',self.panel,models))
        check(self.total==sum(c.read(p)['n'] for p in (ROOT/'packets').glob('*/receipt.json'))
              ==sum(h['new_flights'] for h in self.history)+4*672,'incomplete inventory')
        files=report.render(self.panel,rows,self.history,frozen)
        for name,buf in files.items():
            path=ROOT/'report'/name
            if self.verify:
                check(path.read_bytes()==buf,'inconsistent report '+name)
            else:
                c.atom(path,buf)
        metrics={m:t.metrics(v) for m,v in rows.items()}
        self.save('summary.json',dict(selected,new_flights=self.total,metrics=metrics))
        print('PANEL evaluation', {k:v['hits'] for k,v in metrics.items()},len(self.panel),flush=True)


def main(mode,original,seqroot):
    check(mode in ('check','run','verify') and all(p!=ROOT and not p.is_relative_to(ROOT)
          and not ROOT.is_relative_to(p) for p in (original,seqroot)), 'invalid paths')
    if mode=='check':
        model=source.preflight(original,seqroot)
        info,panel=seal(mode)
        print('CURRICULUM_READY',info['id'],model['sha256'],len(panel),plan.MAX_FLIGHTS,flush=True)
        return
    info,panel=seal(mode)
    if mode=='verify':
        receipt=c.read(ROOT/'complete.json')
        check(receipt['files']==hashes(ROOT) and receipt['experiment']==info['id'],'archive changed')
    else:
        check(os.environ.get('SLURM_CPUS_PER_TASK')==str(plan.WORKERS)
              and len(os.sched_getaffinity(0))>=plan.WORKERS,'wrong allocation')
        check(not (ROOT/'complete.json').exists() and not (ROOT/'STOP').exists(),'done or stopped')
        job=os.environ['SLURM_JOB_ID']
        t.save(ROOT/'jobs'/f'{job}.json',dict(job=job,experiment=info['id'],affinity=sorted(os.sched_getaffinity(0))))
    study=Curriculum(info,panel,source.load(original,seqroot),verify=mode=='verify')
    print('CENTER_LOADED',study.start['sha256'],len(study.trajectory),flush=True)
    if mode=='verify':
        study.execute()
        check(study.total==receipt['flights'],'replay inventory changed')
        print('CURRICULUM_VERIFIED',study.key,study.total,flush=True)
        return
    with ProcessPoolExecutor(plan.WORKERS,mp_context=get_context('spawn'),initializer=flights.init) as pool:
        study.pool=pool
        study.execute()
    t.save(ROOT/'complete.json',dict(experiment=study.key,flights=study.total,job=job,files=hashes(ROOT)))
    print('CURRICULUM_COMPLETE',study.key,study.total,flush=True)


if __name__=='__main__':
    import fcntl
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            main(sys.argv[1],*(Path(p).resolve(strict=True) for p in sys.argv[2:]))
        except BaseException:
            if sys.argv[1]!='verify':
                c.atom(ROOT/'errors'/('stop_'+str(time.time_ns())+'.log'),traceback.format_exc().encode())
            raise
