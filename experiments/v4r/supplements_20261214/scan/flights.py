"""V4R region scan. The execution chain is imported unchanged from the pinned tree."""
from __future__ import annotations
import os, sys, time, json, hashlib, gzip, dataclasses, math
from pathlib import Path
from design import CONFIG, COMMIT, BASELINE, PROTOCOL as P, HERE, W, require, canonical, digest, fingerprint
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
for name in ['CF_RUNTIME','TARGET_RL_LIBRARY','AOA_OBJECTIVE','AOA_SURROGATE','AOA_SAFETY_VARIANT']:
    os.environ.pop(name,None)
os.environ['CERTIFIED_FLIGHT_REQUIRE_COMPILED']='1'
os.environ['TARGET_RL_CONFIG']=CONFIG
ROOT=Path(os.environ['REACH_SRC']).resolve()
sys.path.insert(0,str(ROOT/'src'))
from target_rl import config, flight as F
from target_rl.region import NOMINAL
from target_rl.scenario import Target
from target_rl.chain import core
from target_rl.plan_evidence import RecordedChainFlight, flight_result, json_value
from target_rl.v4r.validation import validate_outcome
from target_rl.plan_identity import dependency_manifest, source_identity, content_hash, runtime_versions
from target_rl.v4r.contracts import validate as check_contract
cfg=config.load()
os.environ['CF_RUNTIME']=cfg['chain']['runtime']
require(config.ROOT.resolve()==ROOT and content_hash(cfg)==P['resolved_config_sha256'],'unexpected configuration')
require(dataclasses.asdict(NOMINAL)==P['scenario'],'unexpected nominal scenario')
require(cfg['actions']['morph_levels']==W and cfg['reach_grid']['switch_s']==P['switch_s'],'scenario levels')
require(cfg['hit']==P['tolerance'] and cfg['reach_grid']['kind']=='chain_constant','grid contract')

def identity(plans):
    check_contract(cfg)
    src=source_identity(ROOT)
    require(src['commit']==COMMIT and src['source_clean'],'frozen source required')
    require(digest(ROOT/CONFIG)==P['config_sha256'] and digest(ROOT/cfg['chain']['runtime'])==P['runtime_sha256'],'file identity')
    phys=dependency_manifest(cfg, ROOT, active_only=True)
    require(phys['sha256']==P['physical_inputs_sha256'] and phys['candidate_count']==2091 and phys['candidate_mode']=='all','physical dependencies')
    require(phys['runtime']['safety_options']['lookahead_enabled'] is False and cfg['chain']['true_ocp_fallback'] is True,'runtime options')
    old=os.environ.get('REACH_PREVIOUS')
    if old:
        previous=json.loads((Path(old)/'results'/'identity.json').read_text(encoding='utf8'))
        require(previous['source_commit']==COMMIT and previous['source_files_sha256']==src['sha256'] and
                previous['resolved_config_sha256']==content_hash(cfg) and previous['physical_dependencies']==phys,'prior V4R input mismatch')
    files={f.name:digest(f) for f in HERE.iterdir() if f.is_file() and f.suffix in {'.py','.json','.csv','.sh','.sbatch','.md','.html'}}
    manifest=dict(protocol=P,plans_id=fingerprint(plans),scripts=files,source=src,config=cfg,physical=phys,
                  runtime=runtime_versions(),python_sha256=digest(sys.executable))
    return {**manifest,'id':fingerprint(manifest)}

def check_runtime():
    env=core(False)['env']
    require(env.oracle_enabled and env.lookahead_guard is None and len(set(env.db.candidates))==2091,'runtime contract')
    require(env.db.ids[env.start]==BASELINE and len(env.db.ids)==2091,'geometry contract')
    return env

TRACE=['start_s','end_s','requested_CL','requested_w','h_m','V_mps','gamma_rad','D_km','source_index','target_index',
       'transition_start_s','fraction_end','cumulative_switches','cumulative_min_margin','reason']
class ObservedFlight(RecordedChainFlight):
    def _chain_step(self,level):
        t0=float(self.t)
        super()._chain_step(level)
        tr=self.chain_state['transition']
        ii=int(tr.source); jj=int(tr.target)
        phys=core(False)['env']
        if not self.morph:
            require(ii==jj==phys.start and self.n_switches==0 and phys.db.fixed==phys.start,'fixed geometry moved')
        else:
            require(phys.db.fixed is None,'morphing remained locked')
        require(tr.duration==8.,'transition time changed')
        self.ledger.append([t0,float(self.t),float(self.cl_t),float(self.w_cur),float(self.x[0]),float(self.x[1]),
                            float(self.x[2]),float(self.range_km()),ii,jj,float(tr.started),float(tr.fraction(self.t)),
                            int(self.n_switches),float(self.min_margin),self.reason])

def new_env(p):
    env=ObservedFlight(NOMINAL,Target('none',0.,0.),p['mode']=='morph')
    env.ledger=[]
    require(not env.phys and not env.failed and env.t==0,'incorrect start')
    return env
def tick(env,p):
    # Exactly the two-phase command loop from target_rl.region._chain_job.
    k=0 if env.t<cfg['reach_grid']['switch_s']-1e-9 else 1
    env.cl_t=float(p['cl'][k])
    iw=env.w['w_levels'].index(p['w'][k] if env.morph else 0.)
    env.step(F.encode(env.w['cl_levels'].index(0.),iw,env.morph))

def check_record(rec,p,exp_id):
    require(rec['plan']==p and rec['experiment']==exp_id,'plan / experiment mismatch')
    raw=rec['raw']
    validate_outcome(raw,context=p['case_id'],cfg=cfg)
    complete=raw['reason']=='END'
    require(rec['complete'] is complete,'endpoint classification')
    ledger=rec['steps']
    stats=raw['evidence_stats']
    require(len(ledger)==stats['attempted_steps'] and sum(raw['channels'].values())==stats['committed_steps'],'step counts')
    require(raw['t_end']==3.*stats['committed_steps'] and ledger and (not complete or len(ledger)==400),'time accounting')
    start=rec['fixed_index']
    require(rec['columns']==TRACE and rec['start_geometry']==BASELINE,'trace schema')
    require(start==check_runtime().start,'geometry index')
    for j,row in enumerate(ledger):
        phase=int(j>=200)
        require(len(row)==len(TRACE) and all(math.isfinite(x) for x in row[:-1]),'nonfinite trace')
        require(row[0]==3*j and row[1] in (3*j,3*j+3) and (row[1]==3*j+3 or j+1==len(ledger)),'bad step')
        require(row[2]==p['cl'][phase] and row[3]==p['w'][phase],'applied plan differs')
        require(0<=row[8]<2091 and 0<=row[9]<2091 and 0<=row[11]<=1,'invalid geometry')
        require(row[14]==(raw['reason'] if j+1==len(ledger) else None),'unexpected terminal record')
        if p['mode']=='fixed': require(row[8]==row[9]==start and row[12]==0,'fixed lock')
    end=ledger[-1]
    require(end[1]==raw['t_end'] and end[5]==raw['V_end'] and end[7]==raw['range_km'] and
            end[4]==raw['h_end'] and end[12]==raw['n_switches'] and end[13]==raw['min_margin'],'terminal record mismatch')
    require(rec['status']==('END' if complete else raw['failure_category']),'status changed')
    return rec

def fly(p,exp_id):
    started=time.perf_counter()
    runtime=check_runtime()
    env=new_env(p)
    while not env.done:
        tick(env,p)
    r=flight_result(env, time.perf_counter()-started)
    complete=r['reason']=='END'
    record=dict(experiment=exp_id,plan=p,complete=complete,status='END' if complete else r['failure_category'],
                start_geometry=BASELINE,fixed_index=int(runtime.start),raw=r,columns=TRACE,steps=env.ledger)
    return check_record(record,p,exp_id)

def reduced(rec):
    p=rec['plan']; raw=rec['raw']; s=raw['evidence_stats']; good=rec['complete']
    return dict(case_id=p['case_id'],pair_id=p['pair_id'],mode=p['mode'],i=p['ij'][0],j=p['ij'][1],
                cl1=p['cl'][0],cl2=p['cl'][1],w1=p['w'][0],w2=p['w'][1],
                status=rec['status'],reason=raw['reason'],complete=good,t_end=raw['t_end'],
                D_km=raw['range_km'] if good else None,V_mps=raw['V_end'] if good else None,
                last_D_km=raw['range_km'],last_V_mps=raw['V_end'],last_h_m=raw['h_end'],
                switches=raw['n_switches'],min_margin=raw['min_margin'],committed_steps=s['committed_steps'],
                ocp_attempts=s['oracle_attempts'],physical_violation=raw['physical_violation'],wall_s=raw['wall_s'])
