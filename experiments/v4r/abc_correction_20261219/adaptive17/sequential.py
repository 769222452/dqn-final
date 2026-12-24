"""One paired center study. Separate the training iterate from the retained policy."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import os
import sys
import time
import traceback
from . import contract as t, flights, learn, sequential_design as sd, sequential_report as report
from .contract import ROOT, c, ca, check, digest, file_sha256
from .run import hashes
from .sequential_heads import heads


def update(champion, candidate, decision):
    check(type(decision['accepted']) is bool and decision['accepted']==(not decision['reasons']),
          "inconsistent gate")
    return candidate, candidate if decision['accepted'] else champion


def outcome(raw):
    return {name:[x['row'] for x in records] for name,records in raw.items()}


def paired(points, raw, g):
    rows=outcome(raw)
    return t._paired_gate(points,rows['parent'],rows['candidate'],sd.admission(points,g))


def publish(name, obj, readonly):
    path=ROOT/name
    if readonly:
        check(path.read_bytes()==c.encode(ca.json_value(obj)), 'record changed '+name)
    else:
        t.save(path,obj)


class Study:
    def __init__(self, source, data, *, verify=False):
        self.source=source
        (self.info,self.training,self.panels,self.old,bc,first,old12)=data
        self.key=self.info['id']
        self.heads=heads(bc,old12,self.key)
        self.latest=self.champion=bc
        self.first=first
        self.history=[]
        self.trajectory=[]
        self.total=0
        self.verify=verify
        self.pool=None
        self.bindings=[]
        x=self.training[1]['admit']
        raw=sd.archive(source,'g01_admit',sd.SOURCE,x,dict(candidate=first,parent=bc),False)
        self.initial=paired(x,raw,1)
        check(self.initial=={k:self.old[1][k] for k in self.initial}
              and not self.initial['accepted'],'first gate did not replay')

    def save(self,name,obj):
        publish(name,obj,self.verify)

    def fly(self,tag,points,models,collect=False):
        self.total+=len(points)*len(models)
        check(self.total<=sd.BUDGET,'over budget')
        if self.verify:
            return sd.archive(ROOT,tag,self.key,points,models,collect)
        return flights.phase(self.pool,self.key,tag,points,models,collect)

    def collect(self,g):
        parts=self.training[g]
        points=parts['fit']+parts['hold']
        raw=sd.collection(self.source,parts,g,self.heads['bc'])
        if g>=2:
            tag=f'g{g:02d}_collect'
            raw.update(self.fly(tag,points,{'student':self.latest},True))
            self.bindings.append(file_sha256(ROOT/'packets'/tag/'receipt.json'))
        self.trajectory.extend(dict(p,teacher=raw['teacher'][j],student=raw['student'][j] if g else None)
                               for j,p in enumerate(points))
        if g:
            check(all(x['row']['controller']['policy_sha256']==self.latest['sha256']
                      for x in raw['student']), 'unexpected collector')
            return t.metrics([x['row'] for x in raw['student']])

    def fit(self,g,balanced=False):
        parent=self.latest
        old=parent['fit_identity']
        check(old['generation']==g-1 and not old.get('pooled_diagnostic')
              and old['experiment']==(sd.SOURCE if g==2 else self.key) and (not balanced or g==12)
              and len(self.bindings)==g-1,'wrong training lineage')
        name=f'fits/g{g:02d}'+('_pooled' if balanced else '')+'.json'
        binding=digest(dict(experiment=self.key, generation=g, source=sd.RECORD,
                            training=self.bindings, parent=parent['sha256'],balanced=balanced))
        if self.verify or (ROOT/name).exists():
            r=c.read(ROOT/name)
            d=r['diagnostics']
            check(r['binding']==binding and r['digest']==digest(d),'incompatible fit receipt')
            candidate=flights.model(d['policy'])
        else:
            start=time.monotonic()
            candidate,d=learn.fit(self.trajectory,parent,g,self.key,balanced=balanced,
                                  import_first=(sd.SOURCE,sd.FIRST) if g==2 else None)
            check(flights.publish_model(candidate)==d['policy'],'fit identity mismatch')
            self.save(name,dict(binding=binding,diagnostics=d,digest=digest(d),seconds=time.monotonic()-start))
        meta=candidate['fit_identity']
        check(meta==d['identity'] and meta['generation']==g and meta['experiment']==self.key
              and meta['parent']==parent['sha256'] and meta.get('pooled_diagnostic',False) is balanced
              and meta['plan_data'][:-1]==old['plan_data'] and len(meta['plan_data'])==g+1
              and d['collectors']=={str(e['generation']):e['collector'] for e in self.history}
              | {str(g):parent['sha256']}, 'invalid fit/collector chain')
        return candidate

    def train(self):
        self.collect(0)
        for g in range(1,13):
            before=self.champion['sha256']
            collector=self.latest['sha256']
            stats=self.collect(g)
            if g==1:
                candidate=self.first
                gate=self.initial
            else:
                candidate=self.fit(g)
                if g==12:
                    self.balanced=self.fit(g,True)
                    check(candidate['fit_identity']['plan_data']==self.balanced['fit_identity']['plan_data'],
                          'different training data')
                points=self.training[g]['admit']
                raw=self.fly(f'g{g:02d}_admit',points,dict(parent=self.champion,candidate=candidate))
                gate=paired(points,raw,g)
            self.latest,self.champion=update(self.champion,candidate,gate)
            item=dict(generation=g,collector=collector,champion_before=before,candidate=candidate['sha256'],
                      champion_after=self.champion['sha256'],gate=gate,collector_metrics=stats,
                      original_candidate_metrics=self.old[g]['candidate_metrics'])
            self.save(f'decisions/g{g:02d}.json',item)
            self.history.append(item)
            print('DECISION',g,gate['accepted'],gate['parent_metrics']['hits'],
                  gate['candidate_metrics']['hits'],gate['reasons'],flush=True)
        self.trajectory.clear()

    def panel(self,name,models):
        points=self.panels[name]
        rows=outcome(self.fly(name,points,models))
        print('PANEL',name,{k:t.metrics(v)['hits'] for k,v in rows.items()},len(points),flush=True)
        return dict(points=points,rows=rows)

    def execute(self):
        a=self.panel('heads',self.heads)
        self.train()
        models=dict(bc=self.heads['bc'],champion=self.champion,latest=self.latest,balanced=self.balanced)
        self.save('history.json',self.history)
        selected=dict(experiment=self.key,history_sha=digest(self.history),
                      applied=self.champion['sha256'],accepted=[x['generation'] for x in self.history
                                                               if x['gate']['accepted']])
        self.save('selected.json', selected)
        frozen=dict(selected,models={k:v['sha256'] for k,v in (self.heads|models).items()},
                    panel_sha=self.info['panel_sha'],teacher_sha=c.teacher_model()['sha256'])
        self.save('frozen.json',frozen)
        print('FROZEN',selected,flush=True)
        b=self.panel('evaluation',models)
        check(self.total==sd.BUDGET==sum(c.read(p)['n'] for p in (ROOT/'packets').glob('*/receipt.json')),
              'flight inventory')
        panels={'heads':a,'evaluation':b}
        files=report.render(panels,self.history,frozen)
        for name,buf in files.items():
            target=ROOT/'report'/name
            if self.verify:
                check(target.read_bytes()==buf,'report mismatch '+name)
            else:
                c.atom(target,buf)
        self.save('summary.json',dict(selected,new_flights=self.total,
                  metrics={k:{m:t.metrics(v) for m,v in p['rows'].items()} for k,p in panels.items()}))


def main(mode,source):
    check(mode in ('check','run','verify') and not (source==ROOT or ROOT.is_relative_to(source)
          or source.is_relative_to(ROOT)), 'mode or path')
    study=Study(source,sd.prepare(source),verify=mode=='verify')
    publish('identity.json',study.info,mode!='check')
    publish('panels.json',study.panels,mode!='check')
    if mode=='check':
        print('SEQUENTIAL_READY',study.key,sd.BUDGET,flush=True)
        return
    if mode=='verify':
        receipt=c.read(ROOT/'complete.json')
        check(receipt['files']==hashes(ROOT) and receipt['experiment']==study.key
              and receipt['flights']==sd.BUDGET,'archive changed')
        study.execute()
        print('SEQUENTIAL_VERIFIED',study.key,study.total,flush=True)
        return
    check(os.environ.get('SLURM_CPUS_PER_TASK')==str(t.WORKERS)
          and len(os.sched_getaffinity(0))>=t.WORKERS,'wrong allocation')
    check(not (ROOT/'complete.json').exists() and not (ROOT/'STOP').exists(),'done or stopped')
    job=os.environ['SLURM_JOB_ID']
    t.save(ROOT/'jobs'/f'{job}.json',dict(job=job,experiment=study.key,affinity=sorted(os.sched_getaffinity(0))))
    with ProcessPoolExecutor(t.WORKERS,mp_context=get_context('spawn'),initializer=flights.init) as pool:
        study.pool=pool
        study.execute()
    t.save(ROOT/'complete.json',dict(experiment=study.key,flights=study.total,job=job,files=hashes(ROOT)))
    print('SEQUENTIAL_COMPLETE',study.key,study.total,flush=True)


if __name__=='__main__':
    import fcntl
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            main(sys.argv[1],Path(sys.argv[2]).resolve(strict=True))
        except BaseException:
            if sys.argv[1]!='verify':
                c.atom(ROOT/'errors'/('stop_'+str(time.time_ns())+'.log'),traceback.format_exc().encode())
            raise
