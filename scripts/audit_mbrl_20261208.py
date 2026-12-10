"""Reproduce the retrospective data audit from the archived December 8 inputs. No flight or fitting."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from audit_learned_drag import audit_files, load
from audit_plan_labels import audit as audit_labels
from target_rl import config
from target_rl.plan_identity import file_sha256
from target_rl.v4r.paired_identity import controller_contracts, verify_development_split, verify_selection


def run(data, rounds, archive_index):
    from v4r_learned_drag import BASELINE, cases_for
    root = Path(__file__).resolve().parents[1]
    cfg_file = 'configs/v4r_decision_restart_s23.yaml'
    os.environ['TARGET_RL_CONFIG'] = str(root / cfg_file)
    cfg = config.load()
    opened = load(data/'evaluation_opened.json')
    dev = load(data/'dev_eval_result.json')
    selected = load(data/'selected.json')
    commit = 'dadd94b181f2a8746c462f195336bdc6f40b8338'
    if (opened['source'] != dict(commit=commit, tracked_changes=False) or opened['seeds'] != [72000, 72255]
            or opened['methods'] != [BASELINE, 'mbrl_policy']):
        raise ValueError('archive is not the frozen paired evaluation')
    source_hashes = {}
    worktree_hashes = {}
    for name in (cfg_file, cfg['v4r']['region_file'], 'src/target_rl/v4r/contracts.py',
                 'src/target_rl/region.py', 'src/target_rl/flight.py'):
        frozen = subprocess.check_output(['git', '-C', str(root), 'show', f'{commit}:{name}'])
        local_digest = hashlib.sha256((root/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        allowed = {hashlib.sha256(frozen.replace(b'\r\n', b'\n')).hexdigest()}
        if name == 'src/target_rl/flight.py':
            # Reviewed change to world() cache identity only. Keep whole-file verification
            # for this historical audit; a subsequent edit requires a fresh review.
            allowed.add('73fb75153bdeb15e0259dc68d79ce989e398974012afb13253061f7e0cc9237f')
        if local_digest not in allowed:
            raise ValueError(f'frozen input changed: {name}')
        source_hashes[name] = hashlib.sha256(frozen).hexdigest()
        worktree_hashes[name] = local_digest
    policies = {f'mbrl_v{i}': data/f'policy_v{i}.json' for i in (1, 2, 3)}
    verify_development_split(dev, data/'dev_manifest.json')
    verify_selection(dev, policies)
    hits = {name: dev['summary']['methods'][name]['hits'] for name in policies}
    winner = max(policies, key=lambda name: (hits[name], name))
    if selected['selected'] != winner or selected['all_dev_hits'] != hits:
        raise ValueError('archived selection disagrees with the development rule')
    verify_selection({'opened': opened}, {'mbrl_policy': policies[winner]})
    models = {'mbrl_policy': load(policies[winner])}
    cases = cases_for(*opened['seeds'])
    methods = opened['methods']
    manifest = dict(cases=cases, methods=methods, controllers=controller_contracts(
        methods, models, BASELINE, opened['certifier_q_margin']), models=opened['models'],
        source=opened['source'], resolved_config=cfg)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'manifest.json'
        path.write_bytes(json.dumps(manifest, indent=1, allow_nan=False).encode('utf-8'))
        evaluation = audit_files(path, data/'evaluation_opened.json', data/'evaluation_flights.jsonl',
                                 data/'evaluation_result.json', archive_index=archive_index)
    if evaluation['status'] != 'VALID':
        raise ValueError('\n'.join(evaluation['errors']))
    evaluation['frozen_source_commit'] = commit
    evaluation['source_blob_sha256'] = source_hashes
    evaluation['audit_worktree_sha256_lf'] = worktree_hashes
    evaluation['selection_input_sha256'] = {name: file_sha256(data/name)
                                           for name in ('dev_eval_result.json', 'selected.json')}
    labels = dict(development_hits=hits, selected=winner, unique_npz_count=0, collection_rounds={}, policies={})
    for version, (name, policy) in enumerate(policies.items(), 1):
        report = audit_labels(policy, [rounds/f'r{i}' for i in range(version)])
        for i, rnd in enumerate(report['rounds']):
            rnd.pop('correction_dimensions_by_phase')
            tag = f'r{i}'
            if tag not in labels['collection_rounds']:
                entries = load(rounds/tag/'index.json')['flights']
                if any(type(e['hit']) is not bool for e in entries):
                    raise ValueError(f'invalid archived hit flag in {tag}')
                labels['collection_rounds'][tag] = dict(index_sha256=rnd['index_sha256'], files=len(entries),
                    plans=sum(e['n_plans'] for e in entries), collection_hits=sum(e['hit'] for e in entries))
                labels['unique_npz_count'] += len(entries)
        labels['policies'][name] = report
    return evaluation, labels


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('data', 'rounds', 'archive-index', 'out'):
        parser.add_argument('--'+option, type=Path, required=True)
    args = parser.parse_args()
    data, rounds, archive, output = (p.resolve() for p in (args.data, args.rounds, args.archive_index, args.out))
    if output.exists():
        parser.error('output already exists; choose a new directory')
    evaluation, labels = run(data, rounds, archive)
    output.mkdir(parents=True, exist_ok=False)
    for filename, report in [('paired_audit.json', evaluation), ('label_audit.json', labels)]:
        (output/filename).write_bytes((json.dumps(report, indent=2, allow_nan=False)+'\n').encode('utf-8'))
    print(f"Matched {evaluation['archive_files_matched']} flight archives and {labels['unique_npz_count']} label files.")
