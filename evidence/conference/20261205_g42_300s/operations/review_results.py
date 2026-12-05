"""Read-only validation and all-seed descriptive analysis after cloud completion."""
import hashlib,importlib.util,json
from pathlib import Path
import numpy as np

HERE=Path(__file__).parent
ROOT=HERE/'review_raw'
SRC=Path('D:/work/conference-300s-g42-20261205')
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def objsha(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

spec=importlib.util.spec_from_file_location('frozen_report',SRC/'experiments/conference_300s_g42/report.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
scenarios=r.scenarios_from(SRC/'experiments/conference_300s_g42/scenarios.json')
rows=r.case_matrix(ROOT,scenarios)
saved=load(ROOT/'report/REPORT_SUMMARY.json')
assert r.method_summary(rows)==saved['methods']
pairs,differences=r.paired_statistics(rows)
assert pairs==saved['pairs']
g=load(ROOT/'GENERALIZATION.json');f=load(ROOT/'FROZEN.json')
assert g['frozen_manifest_sha256']==sha(ROOT/'FROZEN.json')
assert f['protocol_sha256']==sha(SRC/'experiments/conference_300s_g42/protocol.json')
assert f['scenarios_sha256']==sha(SRC/'experiments/conference_300s_g42/scenarios.json')
assert len(f['policies'])==14
for item in f['policies']:
 p=ROOT/item['path'];assert sha(p)==item['sha256']
 method=p.stem;run=ROOT/'train'/method
 receipt=load(run/'TRAIN_COMPLETE.json');state=load(run/'state.json')
 assert receipt['state_sha256']==sha(run/'state.json')
 assert receipt['identity_sha256']==objsha(load(run/'identity.json'))
 assert receipt['accepted_iterations']==sum(bool(x['accepted']) for x in state['history'])
 assert len(state['history'])==state['iteration']==receipt['iteration']
 assert not any(x['accepted'] for x in state['history'][-12:])
 assert receipt['reason']=='no candidate accepted in 12 iterations'
 assert load(p)['training_state_sha256']==sha(run/'state.json')

index={(c['mode'],c['seed'],c['scenario']['scenario_id']):c for c in g['cases']}
ids=sorted(s['scenario_id'] for s in scenarios if s['scenario_id']!='nominal')
seeds=(17,23,41,59,83,97,101)
def vector(mode,seed):return np.array([index[mode,seed,s]['range_km'] for s in ids])
mc,fc=vector('morph',None),vector('fixed',None)
mm=np.array([vector('morph',s) for s in seeds]);ff=np.array([vector('fixed',s) for s in seeds])
def stats(v):
 mean,lo,hi=r.bootstrap_mean(v)
 return {'mean_km':mean,'ci95_scenario_low_km':lo,'ci95_scenario_high_km':hi,
         'positive_scenarios':int(np.sum(v>1e-9)),'negative_scenarios':int(np.sum(v < -1e-9)),
         'unchanged_scenarios':int(np.sum(np.abs(v)<=1e-9)),
         'worst_km':float(np.min(v)),'best_km':float(np.max(v))}
seedwise=[]
for j,s in enumerate(seeds):
 seedwise.append({'seed':s,'morph_learning_gain':stats(mm[j]-mc),'fixed_learning_gain':stats(ff[j]-fc),
                  'morph_minus_fixed':stats(mm[j]-ff[j])})
stage=load(HERE/'latest_status.json')['stages']
summary={
 'validation':'PASS','scientific_results_recomputed':False,
 'saved_method_and_paired_statistics_reproduced':True,'frozen_policy_and_training_receipts_verified':14,
 'total_evaluations':len(rows),'completed_300s':sum(bool(x['completed']) for x in rows),
 'physical_violation_records':sum(x['physical_violation_records'] for x in rows),
 'all_fixed_geometry_verified':all(x['fixed_geometry_verified'] and x['geometry_changes']==0 for x in rows if x['mode']=='fixed'),
 'test_scenarios':40,'nominal_scenarios_separate':1,
 'seeds':seedwise,
 'aggregate_basis':'Average all seven seeds within each held-out scenario, then bootstrap the 40 scenarios; not 280 independent scenarios. These are post-run descriptive summaries, not policy selection.',
 'morph_constant_minus_fixed_constant':stats(mc-fc),
 'morph_rl_minus_morph_constant_all_seeds':stats(mm.mean(axis=0)-mc),
 'fixed_rl_minus_fixed_constant_all_seeds':stats(ff.mean(axis=0)-fc),
 'morph_rl_minus_fixed_rl_all_seeds':stats(mm.mean(axis=0)-ff.mean(axis=0)),
 'test_range_means_km':{'fixed_constant':float(fc.mean()),'fixed_rl_all_seeds':float(ff.mean()),'morph_constant':float(mc.mean()),'morph_rl_all_seeds':float(mm.mean())},
 'geometry_changes_by_mode':{mode:{'min':min(x['geometry_changes'] for x in rows if x['mode']==mode),'max':max(x['geometry_changes'] for x in rows if x['mode']==mode),'mean':float(np.mean([x['geometry_changes'] for x in rows if x['mode']==mode]))} for mode in ('fixed','morph')},
 'stage_wall_s':{k:v['wall_s'] for k,v in stage.items()},
 'pipeline':load(ROOT/'PIPELINE.json'),'teacher':load(ROOT/'surrogate/label_summary.json'),
 'report_input_pipeline_hash_note':'Original report hashed PIPELINE during its RUNNING report stage. Final COMPLETE PIPELINE is retained; original REPORT_INPUTS is not altered.'}
(HERE/'REVIEW_STATISTICS.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k not in ('seeds','stage_wall_s')},ensure_ascii=False,indent=2))
