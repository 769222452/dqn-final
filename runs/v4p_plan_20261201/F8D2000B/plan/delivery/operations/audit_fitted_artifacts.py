"""Read-only checks of completed fitting artifacts; no fitting or flight calls."""
from pathlib import Path
import collections
import hashlib
import json
import os
import sys

REPO = Path('E:/work/target-rl-plan-20261201')
ROOT = REPO / 'runs/v4p_plan_20261201/F8D2000B/plan'
os.environ['TARGET_RL_CONFIG'] = 'configs/plan_feasibility_20261201.yaml'
os.environ['TARGET_RL_LIBRARY'] = 'F8D2000B'
os.environ['CF_RUNTIME'] = 'configs/runtime_v4c.json'
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO/'src'))
import numpy as np
from target_rl.plan_learning import load_selector, select

load = lambda p: json.loads(p.read_text(encoding='utf-8'))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest = load(ROOT/'identity.json')
learning = ROOT/'learning'
assert load(learning/'learning_state.json')['status'] == 'COMPLETED'
rows = [json.loads(line) for line in (ROOT/'plan_labels.jsonl').read_text(encoding='utf-8').splitlines()]
assert len(rows) == 2048
feature_map = {}
for row in rows:
    key = (int(row['case']), float(row['t']))
    if key in feature_map:
        assert feature_map[key] == row['features']
    feature_map[key] = row['features']
keys = sorted(feature_map)
assert len(keys) == 128
X = np.array([feature_map[k] for k in keys], float)
groups = np.array([k[0] for k in keys])
all_groups = set(range(32))
case_lookup = {key: i for i, key in enumerate(keys)}
checked, norms, split_count, predictions = [], 0, 0, 0


def check_norm(p, norm, indices):
    global norms
    values = X[np.array(indices, int)][:, p['inputs']]
    mu, sd = values.mean(0), values.std(0)
    sd[sd < 1e-9] = 1.
    np.testing.assert_allclose(norm['mu'], mu, rtol=0, atol=1e-12)
    np.testing.assert_allclose(norm['sd'], sd, rtol=0, atol=1e-12)
    norms += 1


def check_model(path, allowed):
    global split_count
    artifact = load_selector(path, manifest)
    p = artifact['parameters']
    if p['kind'] != 'base':
        assert set(p['training_scenarios']) == allowed
        assert set(groups[p['training_rows']].tolist()) == allowed
        for fold in p['inner_folds']:
            tr, va = set(fold['training_scenarios']), set(fold['validation_scenarios'])
            assert not tr & va and tr | va == allowed
            split_count += 1
        if p['kind'] == 'ridge':
            check_norm(p, p, p['training_rows'])
        elif p['kind'] == 'mlp':
            assert len(p['members']) == len(p['fit_splits']) == len(p['member_normalizers']) == 5
            for split, norm in zip(p['fit_splits'], p['member_normalizers']):
                tr, va = set(split['training_scenarios']), set(split['early_stop_scenarios'])
                assert not tr & va and tr | va == allowed
                assert set(split['bootstrap_scenarios']) == tr
                assert set(groups[split['training_rows']].tolist()) == tr
                assert set(groups[split['early_stop_rows']].tolist()) == va
                check_norm(p, norm, split['training_rows'])
                split_count += 1
    checked.append(dict(path=str(path.relative_to(ROOT)), sha256=sha(path),
                        selector_sha256=artifact['selector_sha256']))
    return artifact


for seed in range(5):
    seen = collections.Counter()
    for fold in range(4):
        folder = learning/'outer_cv'/f'seed{seed}'/f'fold{fold}'
        result = load(folder/'predictions.json')
        tr, te = set(result['training_scenarios']), set(result['test_scenarios'])
        assert len(tr) == 24 and len(te) == 8 and not tr & te and tr | te == all_groups
        seen.update(te)
        models = {}
        for name in result['selectors']:
            model = check_model(folder/name, tr)
            p = model['parameters']
            models[(p['kind'], p['target'])] = model
        assert len(models) == 8 and len(result['predictions']) == 256
        observed = set()
        for row in result['predictions']:
            key = (int(row['case']), float(row['t']))
            assert key[0] in te
            k = (row['family'], row['target'], *key)
            assert k not in observed
            observed.add(k)
            chosen = select(models[k[:2]], X[case_lookup[key]], key[1])
            assert int(chosen) == row['chosen_plan']
            predictions += 1
    assert seen == collections.Counter({c: 1 for c in range(32)})

index = load(learning/'selectors/index.json')
assert len(index['selectors']) == 41
for entry in index['selectors'].values():
    check_model(learning/'selectors'/entry['path'], all_groups)
assert len(checked) == 201 and predictions == 5120
train_seeds = {c['scenario']['seed'] for c in manifest['training_cases']}
acceptance_seeds = {c['scenario']['seed'] for c in manifest['acceptance_cases']}
assert len(train_seeds) == len(acceptance_seeds) == 32 and not train_seeds & acceptance_seeds
record = dict(status='PASS', experiment_identity=manifest['id'], source_commit=manifest['source']['commit'],
              audit_script_sha256=sha(Path(__file__)), plan_labels_sha256=sha(ROOT/'plan_labels.jsonl'),
              checked_artifacts=len(checked), outer_folds=20, reloaded_predictions=predictions,
              training_only_normalizers_checked=norms, disjoint_splits_checked=split_count,
              training_scenario_seeds=sorted(train_seeds), acceptance_scenario_seeds=sorted(acceptance_seeds),
              artifact_hashes=checked,
              scope='Saved fold isolation, training-only means/std, complete ensemble artifacts, '
                    'and reload reproduction of every outer-fold choice. No refitting, new simulation, '
                    'source/config change, or use of acceptance outcomes.')
output = ROOT/'report/learning_artifact_audit.json'
if output.exists():
    assert load(output) == record, 'Refused to overwrite a different audit'
else:
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(json.dumps({k:v for k,v in record.items() if k not in ('artifact_hashes', 'training_scenario_seeds', 'acceptance_scenario_seeds')}, ensure_ascii=False))
