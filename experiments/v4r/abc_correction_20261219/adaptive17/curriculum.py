"""Single-seed rollout curriculum anchored at the selected sequential center network."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import os
import sys
import time
import traceback

from . import contract as t, learn, flights, curriculum_design as plan
from . import coverage_design as coverage, coverage_report
from . import return_batch, return_learning, return_lineage
from . import curriculum_source as source, curriculum_report as report
from .arm import PAIRED, ARM
from .contract import ROOT, c, ca, check, digest, file_sha256
from .run import hashes
from .sequential import publish, outcome, update
from .sequential_design import archive

OPEN = os.environ.get('ADAPTIVE17_OPEN') == '1'
if OPEN:
    from . import open_design as coverage, open_report as coverage_report, open_initial
    from . import return_checkpoint, return_panel, return_rescue


def init_worker(aero=None):
    flights.init()
    if PAIRED:
        from . import fast_aero
        fast_aero.install(ca.runtime(), morph=flights.MORPH, expected=aero or fast_aero.identity())
    if OPEN:
        open_initial.install()


def study_design(expanded,hybrid):
    """Keep the original profiles at 48 workers and bind the new run separately."""
    if hybrid:
        check(expanded and (t.WORKERS==96 or (PAIRED and OPEN and t.WORKERS==48)), 'invalid coverage allocation')
        return dict(coverage.SPEC,workers=t.WORKERS)
    return (coverage if expanded else plan).SPEC


def seal(mode,*,expanded=False,hybrid=False):
    scheme=coverage if expanded else plan
    design=study_design(expanded,hybrid)
    workers=design['workers']
    panel=coverage.panels() if OPEN else scheme.sample(scheme.depths(scheme.LIMIT),0,'evaluation')
    t.claim(panel,set())
    env=ca.json_value(t.identity(digest(panel),workers=workers))
    check(env['runtime']['workers']==env['design']['workers']==workers,'runtime allocation mismatch')
    body=dict(schema='adaptive17/coverage11/1' if expanded else 'adaptive17/continuation11/1',
              design=design,environment=env,
              source=source.SEQ_ID,source_complete=source.COMPLETE,start=source.MODEL,panel_sha=digest(panel))
    if hybrid:
        check(expanded,'return updates require coverage sampling')
        body.update(schema='adaptive17/coverage11-hybrid/2',hybrid=return_learning.SPEC)
    if OPEN:
        check(hybrid and expanded,'open training requires paired returns')
        body.update(schema=coverage.SPEC['schema'],initial=ca.json_value(open_initial.SPEC),
                    nominal_reference=ca.json_value(open_initial.nominal_reference()))
    if PAIRED:
        from . import paired_center
        body['paired']=paired_center.metadata()
        check(body['paired']['arm']==ARM and body['paired']['source']==body['source']
              and body['paired']['start']==body['start']
              and body['paired']['source_complete']==body['source_complete'], 'paired center drift')
    info=dict(body,id=digest(body))
    publish('identity.json',info,mode!='check')
    publish('panels.json',panel,mode!='check')
    return info,panel


class Curriculum:
    expanded=False
    hybrid=False
    scheme=plan

    def __init__(self,info,panel,inputs,*,verify=False,expanded=False,hybrid=False):
        self.expanded=expanded
        self.hybrid=hybrid
        check((not hybrid or expanded) and info.get('hybrid')==(return_learning.SPEC if hybrid else None),
              'wrong return learning contract')
        self.scheme=coverage if expanded else plan
        check(info['design']==study_design(expanded,hybrid),'wrong sampling profile')
        self.key=info['id']
        self.panel=panel
        self.start,self.trajectory,self.registry=inputs
        self.latest=self.champion=self.start
        self.verify=verify
        self.pool=None
        self.history=[]
        # Rebuilt from sealed fresh receipts on every resume, independent of admission.
        self.rescue_bank=[]
        self.depths=self.scheme.depths()
        self.total=0
        self.training=[]
        self.collectors={str(i):next(p['student']['row']['controller']['policy_sha256']
                         for p in self.trajectory if p['generation']==i) for i in range(1,12)}
        check(self.start['sha256']==info['start']==source.MODEL and len(self.trajectory)==2304
              and len(self.registry)==(9216 if PAIRED else 11712) and digest(panel)==info['panel_sha'],'missing prior study')
        t.claim(panel,self.registry)
        if self.expanded:
            coverage_report.check_source(self.trajectory)

    def save(self,name,obj):
        publish(name,obj,self.verify)

    def charge(self,n):
        cap=return_learning.SPEC['max_flights'] if self.hybrid else self.scheme.MAX_FLIGHTS
        self.total+=n
        check(self.total<=cap,'invalid flight budget')

    def fly(self,tag,points,models,collect=False):
        self.charge(len(points)*len(models))
        if self.verify:
            return archive(ROOT,tag,self.key,points,models,collect)
        return flights.phase(self.pool,self.key,tag,points,models,collect)

    def sampling_args(self):
        if not self.expanded:
            return {}
        return dict(prior=self.history[-1]['fit_totals'] if self.history else coverage.PRIOR)

    def draw(self,r,split,groups=None):
        points=self.scheme.sample(self.depths,r,split,groups,**self.sampling_args())
        t.claim(points,self.registry)
        self.save(f'targets/r{r:02d}_{split}.json',points)
        return points

    def collect(self,r):
        g=plan.ORIGIN+r
        fit=self.draw(r,'fit')
        points=fit+self.draw(r,'hold')
        tag=f'r{r:02d}_collect'
        actor=self.behavior if self.hybrid else self.latest
        self.collectors[str(g)]=actor['sha256']
        raw=self.fly(tag,points,dict(teacher=None,student=actor),True)
        self.training.append(file_sha256(ROOT/'packets'/tag/'receipt.json'))
        self.trajectory.extend(dict(p,teacher=a,student=b)
            for p,a,b in zip(points,raw['teacher'],raw['student'],strict=True))
        # Only actual fit trajectories of the retained actor establish mastery.
        # When roles coincide, its student flight already supplies that exact result.
        refs={k:v[:len(fit)] for k,v in raw.items()}
        if self.champion['sha256']==actor['sha256']:
            refs['retained']=refs['student']
        else:
            refs.update(self.fly(f'r{r:02d}_retained',fit,dict(retained=self.champion)))
        snapshot=self.scheme.observe(self.depths,r,fit,refs,self.history,self.champion['sha256'])
        self.save(f'progress/r{r:02d}.json',snapshot)
        print('PROGRESSION',r,snapshot['depths'],'next',snapshot['next_depths'],
              'fit', {k:(v['hits'],v['n']) for k,v in snapshot['fit_metrics'].items()},flush=True)
        return snapshot,t.metrics([x['row'] for x in raw['student']])

    def explore(self,r):
        # Preserve the sealed fresh manifest. Rescues have a separate, fit-only queue.
        start=len(self.trajectory)-coverage.FIT-coverage.HOLD
        fit=self.trajectory[start:start+coverage.FIT]
        manifest=coverage.sample(self.depths,r,'fit',**self.sampling_args())
        check([{k:v for k,v in p.items() if k not in ('teacher','student')} for p in fit]==manifest,
              'return selection does not match current fit manifest')
        batch=return_batch.run(self.pool,self.key,r,self.behavior['sha256'],fit,verify=self.verify,
                               **(dict(bank=self.rescue_bank) if OPEN else {}))
        self.charge(batch['flights'])
        self.improvement=dict(actor=self.behavior,decisions=self.history,batch=batch)

    def fit(self,r):
        parent=self.latest
        g=plan.ORIGIN+r
        old=parent['fit_identity']
        check(old['generation']==g-1 and old['experiment']==(source.SEQ_ID if r==1 else self.key)
              and len(self.training)==r and not old.get('pooled_diagnostic'),'wrong training lineage')
        name=f'fits/r{r:02d}.json'
        binding_info=dict(experiment=self.key,generation=g,source=source.COMPLETE,
                          training=self.training,parent=parent['sha256'])
        if self.hybrid:
            binding_info['return_learning']=return_learning.binding(parent,self.key,g,self.improvement)
        binding=digest(binding_info)
        if self.verify or (ROOT/name).exists():
            fit=c.read(ROOT/name)
            d=fit['diagnostics']
            check(fit['binding']==binding and fit['digest']==digest(d),'incompatible training record')
            candidate=flights.model(d['policy'])
        else:
            start=time.monotonic()
            candidate,d=learn.fit(self.trajectory,parent,g,self.key,
                import_center=(source.SEQ_ID,source.MODEL) if r==1 else None,
                region_area=coverage.AREA if self.expanded else None,
                **(dict(hybrid=self.improvement) if self.hybrid else {}))
            check(flights.publish_model(candidate)==d['policy'],'candidate hash')
            self.save(name,dict(binding=binding,diagnostics=d,digest=digest(d),seconds=time.monotonic()-start))
        meta=candidate['fit_identity']
        check(meta==d['identity'] and meta['generation']==g and meta['experiment']==self.key
              and meta['parent']==parent['sha256'] and not meta.get('pooled_diagnostic')
              and meta['plan_data'][:-1]==old['plan_data'] and len(meta['plan_data'])==g+1
              and meta.get('imported_experiment')==(source.SEQ_ID if r==1 else None)
              and d['collectors']==self.collectors and candidate['n_flights']==len(self.trajectory)
              and meta.get('region_area_sha256')==(digest(coverage.AREA) if self.expanded else None),
              'fit lineage or history drift')
        if self.expanded:
            coverage_report.check_labels(self.trajectory[-(coverage.FIT+coverage.HOLD):],d,g)
        if self.hybrid:
            return_learning.validate_visits(self.trajectory,g,self.improvement['batch'])
            return_learning.audit(parent,self.key,g,self.improvement,candidate,d,self.trajectory)
        else:
            check('return_learning' not in meta,'unexpected return policy')
        return candidate

    def challenge(self,r,protected,diag):
        """Only current fit references can pick the checkpoint sent to the independent screen."""
        batch=self.improvement['batch']
        count=batch['summary'].get('memory',{}).get('references',0)
        if not count:
            return protected,None
        points=return_rescue.manifest(batch)
        fresh=return_rescue.challenger(protected,diag,batch,self.trajectory)
        models=dict(protected=protected,fresh=fresh)
        if self.verify:
            check(all(flights.model(p['sha256'])==p for p in models.values()),
                  'challenge model archive mismatch')
        tag=f'r{r:02d}_challenge'
        self.save(f'targets/{tag}.json',points)
        # These cases already belong to the fit ledger. Do not draw or re-register them.
        raw=outcome(self.fly(tag,points,models))
        hashes={name:p['sha256'] for name,p in models.items()}
        rows=return_rescue.compress(points,hashes,raw)
        result=return_rescue.decide(points,hashes,rows,self.behavior['sha256'],
                    file_sha256(ROOT/'packets'/tag/'receipt.json'),fresh['return_updates'],batch['evidence'])
        print('FIT_RESCUE',r,result['chosen'],result['outcomes'],flush=True)
        return (fresh if result['chosen']=='fresh' else protected),result

    def screen(self,r,proposal,diag):
        """Choose one full model for admission and the next round's data lineage."""
        baseline=return_checkpoint.imitation(proposal,diag)
        carried=return_checkpoint.carry(baseline,self.behavior)
        proposal,attempt=self.challenge(r,proposal,diag)
        models=dict(collector=self.behavior,imitation=baseline,proposal=proposal)
        if self.verify:
            check(all(flights.model(p['sha256'])==p for p in models.values()),
                  'screen checkpoint archive mismatch')
        points=return_panel.sample(self.depths,r)
        t.claim(points,self.registry)
        tag=f'r{r:02d}_screen'
        self.save(f'targets/{tag}.json',points)
        rows=outcome(self.fly(tag,points,models))
        screen=return_checkpoint.decision(points,rows,{k:p['sha256'] for k,p in models.items()},
                                          file_sha256(ROOT/'packets'/tag/'receipt.json'),carried['sha256'],
                                          fit_choice=attempt['chosen'] if attempt else None)
        selected=carried if screen['choice']=='collector' else models[screen['choice']]
        check(selected['sha256']==screen['selected'],'wrong screened candidate')
        if self.verify and screen['choice']=='collector':
            check(flights.model(selected['sha256'])==selected,'collector carry archive mismatch')
        print('SCREEN',r,screen['choice'],{k:v['reasons'] for k,v in screen.items() if '_vs_' in k},flush=True)
        return selected,screen,attempt

    def advance(self,r):
        n=self.total
        before=self.champion['sha256']
        if self.hybrid:
            lineage=return_lineage.parents(self.history,self.latest['sha256'],before)
            self.behavior=self.champion if lineage['rollback'] else self.latest
            print('TRAINING_PARENT',r,lineage,flush=True)
        collector=(self.behavior if self.hybrid else self.latest)['sha256']
        snapshot,stats=self.collect(r)
        if self.hybrid:
            self.explore(r)
        points=self.draw(r,'admit',snapshot['groups'])
        admission=self.scheme.admission(snapshot,r,points,**self.sampling_args())
        self.save(f'targets/r{r:02d}_assignment.json',admission)
        candidate=self.fit(r)
        if self.expanded:
            diag=c.read(ROOT/f'fits/r{r:02d}.json')['diagnostics']
        if OPEN:
            # The fit receipt continues to describe the proposal, even on veto.
            # Only the selected model can advance as latest, collector or champion.
            candidate,screen,attempt=self.screen(r,candidate,diag)
        rows=outcome(self.fly(f'r{r:02d}_admit',points,dict(parent=self.champion,candidate=candidate)))
        gate=t._paired_gate(points,rows['parent'],rows['candidate'],admission)
        if OPEN:
            gate=return_panel.protect_admission(gate)
        self.latest,self.champion=update(self.champion,candidate,gate)
        item=dict(snapshot,generation=r,fit_generation=plan.ORIGIN+r,collector=collector,
                  champion_before=before,candidate=candidate['sha256'],champion_after=self.champion['sha256'],
                  gate=gate,collector_metrics=stats,new_flights=self.total-n)
        if OPEN:
            item['screen']=screen
            if attempt:
                item['challenge']=attempt
        if self.expanded:
            if self.hybrid:
                batch=self.improvement['batch']
                item['lineage']=lineage
                item['returns']=dict(flights=batch['flights'],evidence=batch['evidence'],
                                     summary=batch['summary'],updates=diag['return_updates'])
                if OPEN:
                    item['returns']['retention']=diag['retention']
            item['coverage']=coverage_report.summarize(diag,r,snapshot)
            item['tiles']=coverage_report.tile_counts(diag['visits'])
            self.save(f'coverage/r{r:02d}.json',item['coverage'])
            self.save(f'coverage/r{r:02d}_tiles.json',item['tiles'])
        self.save(f'decisions/r{r:02d}.json',item)
        self.history.append(item)
        self.depths=snapshot['next_depths'].copy()
        print('DECISION',r,gate['accepted'],gate['parent_metrics']['hits'],
              gate['candidate_metrics']['hits'],gate['reasons'],flush=True)

    def execute(self):
        rounds=self.scheme.ROUNDS if OPEN else plan.ROUNDS
        for r in range(1,rounds+1):
            self.advance(r)
        self.trajectory.clear()
        models=(dict(champion=self.champion) if self.expanded
                else dict(start=self.start,champion=self.champion,latest=self.latest,teacher=None))
        self.save('history.json',self.history)
        selected=dict(experiment=self.key,history_sha=digest(self.history),depths=self.depths,
                      applied=self.champion['sha256'],accepted=[e['generation'] for e in self.history
                                                               if e['gate']['accepted']])
        if self.hybrid:
            selected.update(hybrid=True,return_protocol=digest(return_learning.SPEC))
        self.save('selected.json',selected)
        if OPEN:
            # Reserve the conditional evaluation only after the champion has been sealed.
            extra=coverage.extension(self.depths)
            t.claim(extra,self.registry)
            self.save('extension.json',extra)
            selected['base_panel_sha']=digest(self.panel)
            self.panel=self.panel+extra
        frozen=dict(selected,models={k:v['sha256'] if v else None for k,v in models.items()},
                    panel_sha=digest(self.panel),teacher_sha=c.teacher_model()['sha256'])
        self.save('frozen.json',frozen)
        print('FROZEN',selected,flush=True)
        rows=outcome(self.fly('evaluation',self.panel,models))
        counts=sum(c.read(p)['n'] for p in (ROOT/'packets').glob('*/receipt.json'))
        if self.hybrid:
            receipts=list((ROOT/'returns').glob('*/receipt.json'))
            check(len(receipts)==rounds,'wrong return phase count')
            counts+=sum(c.read(p)['n'] for p in receipts)
        check(self.total==counts
              ==sum(h['new_flights'] for h in self.history)+len(models)*len(self.panel),'incomplete inventory')
        files=(coverage_report if self.expanded else report).render(self.panel,rows,self.history,frozen)
        for name,buf in files.items():
            path=ROOT/'report'/name
            if self.verify:
                check(path.read_bytes()==buf,'inconsistent report '+name)
            else:
                c.atom(path,buf)
        if OPEN:
            metrics={part:t.metrics([v for p,v in zip(self.panel,rows['champion'],strict=True)
                                    if p['panel']==part])
                     for part in sorted({p['panel'] for p in self.panel})}
        else:
            metrics={m:t.metrics(v) for m,v in rows.items()}
        self.save('summary.json',dict(selected,new_flights=self.total,metrics=metrics))
        print('PANEL evaluation', {k:(v['hits'],v['n']) for k,v in metrics.items()},len(self.panel),flush=True)


def main(mode,original,seqroot,profile='curriculum'):
    if PAIRED and mode=='verify':
        from .parallel_verify import verification
        with verification():
            return _main(mode,original,seqroot,profile)
    return _main(mode,original,seqroot,profile)


def _main(mode,original,seqroot,profile='curriculum'):
    check(profile in ('curriculum','coverage','hybrid','open') and OPEN==(profile=='open'),
          'invalid or inconsistent study profile')
    expanded=profile!='curriculum'
    hybrid=profile in ('hybrid','open')
    if expanded:
        check(ROOT.name.endswith('_'+profile), 'need a dedicated coverage or hybrid directory')
    inventory = PAIRED and OPEN and mode=='inventory'
    check((mode in ('check','run','verify') or inventory) and all(p!=ROOT and not p.is_relative_to(ROOT)
          and not ROOT.is_relative_to(p) for p in (original,seqroot)), 'invalid paths')
    if PAIRED:
        from . import paired_center
        check(OPEN and original==seqroot==Path(os.environ['PAIRED_CENTER_ROOT']).resolve(strict=True),
              'wrong paired training root')
        center=paired_center.metadata()
        check(center['arm']==ARM, 'center arm mismatch')
        source.SEQ_ID,source.MODEL,source.COMPLETE = (center[k] for k in ('source','start','source_complete'))
    if mode=='check':
        model={'sha256':source.MODEL} if PAIRED else source.preflight(original,seqroot)
        info,panel=seal(mode,expanded=expanded,hybrid=hybrid)
        cap=return_learning.SPEC['max_flights'] if hybrid else (coverage if expanded else plan).MAX_FLIGHTS
        print('CURRICULUM_READY',info['id'],model['sha256'],len(panel),cap,flush=True)
        return
    info,panel=seal(mode,expanded=expanded,hybrid=hybrid)
    workers=info['design']['workers']
    if mode=='verify' or inventory:
        receipt=c.read(ROOT/'complete.json')
        check(receipt['files']==hashes(ROOT) and receipt['experiment']==info['id'],'archive changed')
        if inventory:
            # Only the manifest has been verified. paired_map.training also checks the
            # frozen model, parent, history, split identities and task hashes.
            print('OPEN_REPLAY_PENDING',info['id'],receipt['flights'],flush=True)
            return
    else:
        check(os.environ.get('SLURM_CPUS_PER_TASK')==str(workers)
              and len(os.sched_getaffinity(0))>=workers,'wrong allocation')
        check(not (ROOT/'complete.json').exists() and not (ROOT/'STOP').exists(),'done or stopped')
        job=os.environ['SLURM_JOB_ID']
        t.save(ROOT/'jobs'/f'{job}.json',dict(job=job,experiment=info['id'],affinity=sorted(os.sched_getaffinity(0))))
    inputs=paired_center.load() if PAIRED else source.load(original,seqroot)
    if PAIRED:
        if mode=='verify':
            check(flights.model(source.MODEL)==inputs[0], 'center copy drift')
        else:
            check(flights.publish_model(inputs[0])==source.MODEL, 'center publication mismatch')
    study=Curriculum(info,panel,inputs,verify=mode=='verify',
                     expanded=expanded,hybrid=hybrid)
    print('CENTER_LOADED',study.start['sha256'],len(study.trajectory),flush=True)
    if mode=='verify':
        study.execute()
        check(study.total==receipt['flights'],'replay inventory changed')
        if PAIRED:
            from .parallel_verify import record_verified
            record_verified(ROOT,ARM,study.key,study.total,receipt)
        print('CURRICULUM_VERIFIED',study.key,study.total,flush=True)
        return
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn'), initializer=init_worker,
                             initargs=(info['environment'].get('paired_aero'),)) as pool:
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
            check(len(sys.argv) in (4,5),'usage: mode original seqroot [profile]')
            main(sys.argv[1],*(Path(p).resolve(strict=True) for p in sys.argv[2:4]),*sys.argv[4:])
        except BaseException:
            if sys.argv[1]!='verify':
                c.atom(ROOT/'errors'/('stop_'+str(time.time_ns())+'.log'),traceback.format_exc().encode())
            raise
