"""End-to-end selector validation using fabricated paired evidence."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from target_rl import config
from target_rl.plan_identity import content_hash, file_sha256
from test_learned_drag_evidence import sample

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from v4r_learned_drag import summarize, cases_for
from target_rl.v4r.paired_identity import evaluation_manifest


@pytest.mark.parametrize('fault', [None, 'summary', 'missing_row', 'unbound'])
def test_selection_checks_paired_rows_before_ranking(tmp_path, fault):
    original_rows, _ = sample()
    baseline = 'strong_pc_morph'
    methods = [baseline, 'mbrl_v1', 'mbrl_v2', 'mbrl_v3']
    controllers = {baseline: {'kind': 'legacy_pc'}}
    models = {}
    policies = []
    for method in methods[1:]:
        policy = {'schema': 'test-policy/1', 'method': method}
        policy['sha256'] = content_hash(policy)
        path = tmp_path/(method+'.json')
        path.write_text(json.dumps(policy), encoding='utf-8')
        policies.append(path)
        models[method] = dict(schema=policy['schema'], sha256=policy['sha256'], file_sha256=file_sha256(path))
        controllers[method] = {'kind': 'mbrl_policy', 'policy_sha256': policy['sha256']}
    cfg = config.load(ROOT/'configs/v4r_decision_restart_s23.yaml')
    cases = cases_for(68000, 68015, allow_configured=True)
    rows = []
    for case in cases:
        original = original_rows[0 if case['case_id'].endswith('_F') else 1]
        for method in methods:
            target = case['target']
            rows.append(dict(original, case_id=case['case_id'], scenario_id=case['scenario_id'],
                             stratum=case['case_id'][-1], method=method, controller=controllers[method],
                             range_km=target['range_km'], V_end=target['speed_mps']))
    manifest = evaluation_manifest(ROOT, cfg, cases, methods, controllers, models, 1)
    opening = dict(seeds=[68000, 68015], cases=len(cases), methods=methods, models=models,
                   source=manifest['source'], manifest_sha256=content_hash(manifest),
                   development_reuse_of_configured_split=False)
    summary = summarize(rows, methods, cases, cfg=cfg)
    if fault == 'summary':
        record = summary['methods']['mbrl_v3']
        record.update(hits=31, hit_rate=31/32, by_stratum={'F': [15, 16], 'M': [16, 16]})
    elif fault == 'missing_row':
        rows.pop()
    elif fault == 'unbound':
        opening.pop('manifest_sha256')
    for filename, payload in [
        ('manifest.json', manifest), ('opened.json', opening),
        ('result.json', dict(schema='v4r-learned-drag-paired-test/2', opened=opening, summary=summary)),
    ]:
        (tmp_path/filename).write_text(json.dumps(payload), encoding='utf-8')
    flights = tmp_path/'flights.jsonl'
    flights.write_text('\n'.join(map(json.dumps, rows))+'\n', encoding='utf-8')
    output, pointer = tmp_path/'selected.json', tmp_path/'selected_path.txt'
    selector = ROOT/'experiments/v4r/mbrl_policy_20261208/select_policy.py'
    result = subprocess.run([sys.executable, '-B', str(selector), '.', output.name, pointer.name,
                             *(p.name for p in policies)], cwd=tmp_path, capture_output=True, text=True)
    if fault:
        assert result.returncode != 0
        expected = {'summary': 'mismatch at', 'missing_row': 'missing 1 cases', 'unbound': 'bound at opening'}
        assert expected[fault] in result.stderr
        assert not output.exists() and not pointer.exists()
    else:
        assert result.returncode == 0, result.stderr
        chosen = json.loads(output.read_text(encoding='utf-8'))
        assert chosen['selected'] == 'mbrl_v3'
        assert chosen['dev_hits'] == 32
        assert chosen['dev_manifest_file_sha256'] == file_sha256(tmp_path/'manifest.json')
        assert chosen['dev_flights_sha256'] == file_sha256(flights)
        assert Path(pointer.read_text(encoding='utf-8').strip()).name == policies[-1].name
