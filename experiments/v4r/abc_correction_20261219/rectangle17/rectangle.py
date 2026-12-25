"""Prospective equal-area L2 survey of one frozen, already verified policy."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import csv
import io
import math
import os
import sys
from adaptive17 import contract as t, open_design as grid, open_initial, flights, evidence
from adaptive17 import sequential_design as records, curriculum, sequential_report
from adaptive17.contract import ROOT, check, c, ca, digest, file_sha256
from adaptive17.run import hashes

HERE=Path(__file__).resolve().parent
PARENT="5f5d39dfb63fa0909e2b0a84982312596d0f1ea20afdf837406e153f1a9f179d"
REV="66d085e0f62610b3351ec9464d77d41482eb0152"
TRAIN_JOB="39802687"
FROZEN_SHA="52a3f88b835f70a289ee35f4a877878e1a645741ba5d6f973d992962107bba33"
HISTORY_SHA="2dd239dec796c35a4491a772dc7d48fee2afad5006fe93e893f3352a21fe7f6d"
TILES=tuple(f'x{i}y{j}' for i in range(-9,17) for j in range(-6,19))
N,STRIDE,BASE,LAYERS=100,1000,62000000,5
SPEC=dict(schema='rectangle17/1',workers=96,L2_base=BASE,stride=STRIDE,
          per_tile=N,tiles=list(TILES),flight_count=N*len(TILES),layers_per_packet=LAYERS,
          target_seed=grid.SEED,initial=ca.json_value(open_initial.SPEC),
          protocol='one uniform goal and one independent L2 seed per tile per layer',
          eligibility='all 65000 attempts, no post-selection, including early terminations',
          ranges_km=[2075,2400],speeds_mps=[1175,1800],step=list(grid.STEP),
          interval='95% Wilson marginal per tile, no simultaneous coverage claim',
          training=False,selection=False,registered_final_test=False)

def sample(j):
    check(type(j) is int and 0<=j<N,'layer index')
    pts=grid._draw(list(TILES),0,'evaluation',BASE+STRIDE*j,panel='rectangle')
    check(len(pts)==len(TILES) and {a['tile'] for a in pts}==set(TILES),'missing tile')
    for i,p in enumerate(pts):
        case=p['case']
        check(p['split']==case['split']=='evaluation' and grid.valid_fit(p)
              and case['scenario']['level']=='L2' and case['scenario']['seed']==BASE+STRIDE*j+i
              and p['curriculum_round']==0,'wrong target or disturbance')
    return pts

def batches():
    for b in range(N//LAYERS):
        points=[p for j in range(b*LAYERS,(b+1)*LAYERS) for p in sample(j)]
        yield f'eval_{b:02d}',points

def inventory(registry):
    before=len(registry)
    manifest={}
    for tag,points in batches():
        t.claim(points,registry)
        manifest[tag]=digest(points)
    check(len(registry)==before+2*SPEC['flight_count'],'repeated target or field')
    return manifest

def parent_data(src):
    check(src.resolve()!=ROOT and src.is_dir() and not ROOT.is_relative_to(src)
          and not src.is_relative_to(ROOT),'invalid roots')
    done=c.read(src/'complete.json')
    resume=(HERE.parent/('adaptive17_open_'+REV[:12])/'resume.id').read_text().strip().split(';')[0]
    check(resume.isdecimal() and resume!=TRAIN_JOB and done['job']==resume and
          done['experiment']==PARENT,'parent not verified')
    def get(name):
        p=src/name
        check(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(src)
              and file_sha256(p)==done['files'][name],'changed parent '+name)
        return c.read(p)
    ident,freeze,summary=map(get,('identity.json','frozen.json','summary.json'))
    for job in (TRAIN_JOB,resume):
        record=get(f'jobs/{job}.json')
        check(record['job']==job and record['experiment']==PARENT,'wrong job identity')
    check(done['files']['history.json']==HISTORY_SHA and done['files']['frozen.json']==FROZEN_SHA,
          'training history or frozen model changed on resume')
    check(ident['id']==PARENT==digest({k:v for k,v in ident.items() if k!='id'})
          and ident['environment']['revision']==REV and ident['initial']==SPEC['initial']
          and ca.json_value(open_initial.nominal_reference())==ident['nominal_reference']
          and ca.json_value(t.identity(ident['panel_sha'],workers=96))==ident['environment'],
          'source, physical model, configuration or initial CL changed')
    history=get('history.json')
    h=freeze['applied']
    check(freeze['experiment']==PARENT and freeze['history_sha']==digest(history)
          and len(history)==40 and history[-1]['champion_after']==h==summary['applied']
          and freeze['models']=={'champion':h}
          and freeze['accepted']==[e['generation'] for e in history if e['gate']['accepted']],
          'selection changed')
    opened=set(grid.CENTER_TILES).union(grid.d_as_tuple(freeze['depths']))
    xy=[grid.indices(k) for k in opened]
    check(len(opened)==136 and opened<=set(TILES)
          and [(min(p),max(p)) for p in zip(*xy)]==[(-9,16),(-6,18)],'extent mismatch')
    model=get('models/'+h+'.json')
    check(model['sha256']==h and model['fit_identity']['generation']==11+max(freeze['accepted'],default=0),
          'policy generation')
    t.pc.verify_policy(model,cfg=c.CFG)
    seen=set()
    for name in ['panels.json','extension.json']+[
            f'targets/r{r:02d}_{s}.json' for r in range(1,41) for s in ('fit','hold','admit')]:
        t.claim(get(name),seen)
    return freeze,model,seen

def bind(src,mode):
    check(curriculum.OPEN and ROOT.name.endswith('_survey') and BASE>max(grid.OFFSET.values())+100000,
          'survey profile or seeds')
    frozen,model,seen=parent_data(src)
    sealed=dict(design=SPEC,parent=PARENT,completion=file_sha256(src/'complete.json'),
                policy=frozen['applied'],rounds=frozen['accepted'],manifests=inventory(seen),
                cfg=digest(c.CFG),driver=(HERE/'revision.txt').read_text().strip(),
                source=file_sha256(HERE/'survey.sha256'))
    key=digest(sealed)
    body=dict(sealed,id=key)
    if mode=='check':
        t.save(ROOT/'identity.json',body)
    check(c.read(ROOT/'identity.json')==body,'survey identity drift')
    return body,frozen,model

def as_csv(rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode('utf8')

def intervals(h,n):
    z=1.959963984540054
    p=h/n
    u=(p+z*z/(2*n))/(1+z*z/n)
    w=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0.,u-w) if h else 0.,min(1.,u+w) if h!=n else 1.

def summarize(rows):
    groups=defaultdict(list)
    check(len(rows)==SPEC['flight_count'] and len({a['case_id'] for a in rows})==len(rows)
          and len({a['seed'] for a in rows})==len(rows),'missing or duplicate flight')
    for a in rows:
        groups[a['tile']].append(a)
    check(set(groups)==set(TILES) and all(len(v)==N for v in groups.values()),'tile denominator')
    out=[]
    for k in TILES:
        i,j=grid.indices(k)
        a,b,u,v=grid.bounds(k)
        subset=groups[k]
        check(all(a<=z['target_range_km']<b and u<=z['target_speed_mps']<v for z in subset),
              'geographic mismatch')
        m=t.metrics(subset)
        lo,hi=intervals(m['hits'],N)
        cats=m.pop('categories')
        check(m['hits']==cats.get('COMPLETED_HIT',0) and 0<=m['physical']<=m['failed']<=N-m['hits']
              and m['hits']+m['failed']+cats.get('COMPLETED_MISS',0)==N,'failure classification')
        out.append(dict(tile=k,x=i,y=j,range_lo=a,range_hi=b,speed_lo=u,speed_hi=v,
                        hit_rate=m['hits']/N,low95=lo,high95=hi,completed_miss=cats.get('COMPLETED_MISS',0),**m))
    return out

def validate(points,fragments,frozen,limits):
    out=[]
    for p,entry in zip(points,fragments,strict=True):
        row=entry['row']
        check(row['scenario_id']==p['case']['scenario_id'],'wrong L2 identity')
        evidence._row(row,p['case'],'champion',frozen,limits)
        out.append(dict(tile=p['tile'],policy_sha256=frozen['applied'],
                        **{k:row[k] for k in sequential_report.FIELDS}))
    return out

def execute(body,frozen,model,pool):
    limits=evidence.audit.validate_paired_config(c.CFG)
    rows=[]
    roles={'champion':model}
    for tag,points in batches():
        check(body['manifests'][tag]==digest(points),'changed panel')
        if pool is None:
            batch=records.archive(ROOT,tag,body['id'],points,roles,False)
        else:
            batch=flights.phase(pool,body['id'],tag,points,roles,False)
        part=validate(points,batch['champion'],frozen,limits)
        rows.extend(part)
        print('ATTESTED',tag,len(rows),sum(x['hit'] for x in rows),flush=True)
    tiles=summarize(rows)
    summary=dict(id=body['id'],policy=body['policy'],overall=t.metrics(rows),tiles=len(tiles))
    files={'cases.csv':as_csv(rows),'tiles.csv':as_csv(tiles),'summary.json':c.encode(summary)}
    for name,b in files.items():
        if pool is not None:c.atom(ROOT/name,b)
        check((ROOT/name).read_bytes()==b,'report drift '+name)
    return summary

def main(mode,src):
    check(mode in ('check','run','verify') and not (ROOT/'STOP').exists(),'stage or STOP')
    body,frozen,model=bind(src,mode)
    if mode=='check':
        print('SURVEY_READY',body['id'],body['policy'],SPEC['flight_count'],flush=True)
        return
    done=ROOT/'complete.json'
    if mode=='verify':
        previous=c.read(done)
        check(previous['id']==body['id'] and previous['files']==hashes(ROOT),'survey archive mismatch')
        summary=execute(body,frozen,model,None)
        check(summary==previous['summary'],'summary mismatch')
        print('SURVEY_VERIFIED',summary,flush=True)
        return
    check(not done.exists() and os.environ['SLURM_CPUS_PER_TASK']=='96'
          and len(os.sched_getaffinity(0))>=96,'resource count or completed run')
    job=os.environ['SLURM_JOB_ID']
    t.save(ROOT/'jobs'/(job+'.json'),dict(job=job,id=body['id'],affinity=sorted(os.sched_getaffinity(0))))
    check(flights.publish_model(model)==body['policy'],'frozen policy')
    with ProcessPoolExecutor(96,mp_context=get_context('spawn'),initializer=curriculum.init_worker) as pool:
        summary=execute(body,frozen,model,pool)
    t.save(done,dict(id=body['id'],job=job,summary=summary,files=hashes(ROOT)))
    print('SURVEY_COMPLETE',summary,flush=True)

if __name__=='__main__':
    import fcntl
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(sys.argv[1],Path(sys.argv[2]).resolve(strict=True))
