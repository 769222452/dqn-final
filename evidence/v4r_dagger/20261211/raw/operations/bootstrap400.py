"""Import exactly matching R0 flights into the user's 400-scenario identity.

The historical 1600-scenario evidence remains untouched. This script refuses
any mismatch in case inputs, scientific source, runtime, model, or file hash.
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys

BASE = Path('/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203')
SOURCE = BASE / 'incoming/full_flight_dagger_400_source_20261210'
OPS = BASE / 'deployment/full_flight_dagger_400_20261210'
OLD = BASE / 'deployment/full_flight_dagger_96_20261210/results'
NEW = OPS / 'results'
EXPERIMENT = SOURCE / 'experiments/v4r/full_dagger_convergence_20261210'
OLD_COMMIT = 'a4bf65a9f6bbea34a82aa81b61a51fec23cead0b'
NEW_COMMIT = '28b6f936a2d9f42debf56e15c57ea53a8ec78c5b'

os.chdir(SOURCE)
sys.path.insert(0, str(EXPERIMENT))
import driver
from target_rl import config
from target_rl.plan_identity import content_hash, file_sha256
from target_rl.v4r.paired_evidence import strict_json
from target_rl.v4r.paired_identity import collection_manifest, verify_collection_index
from v4r_learned_drag import cases_for


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    p = driver.protocol()
    require(p['train_scenarios_per_seed'] == 400 and p['workers'] == 88,
            'unexpected new protocol')
    require(p['training_seed_ranges']['17'] == [80000, 80399],
            'unexpected new seed 17 cohort')
    require(subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() == NEW_COMMIT,
            'new source commit differs')
    old_round = OLD / 'seed_17/round_00'
    new_round = NEW / 'seed_17/round_00'
    if (new_round / 'migration_provenance.json').exists():
        provenance = driver.read_json(new_round / 'migration_provenance.json')
        index = driver.read_json(new_round / 'index.json')
        require(provenance['new_source_commit'] == NEW_COMMIT and len(index['flights']) == 800,
                'existing migration differs')
        verify_collection_index(index, new_round, 'collect')
        print('R0_MIGRATION_ALREADY_VERIFIED', flush=True)
        return
    require(not new_round.exists(), 'partial new migration requires inspection')
    old_identity = driver.read_json(OLD / 'identity.json')
    require(old_identity['source_commit'] == OLD_COMMIT,
            'old experiment source commit differs')
    old_manifest = driver.read_json(old_round / 'collection_manifest.json')
    require(old_manifest['source']['commit'] == OLD_COMMIT and
            old_manifest['stage'] == 'collect' and
            old_manifest['collection']['seeds'] == [80000, 81599] and
            old_manifest['configured_workers'] == 88,
            'old R0 collection identity differs')
    cases = cases_for(80000, 80399)
    require(len(cases) == 800 and old_manifest['cases'][:800] == cases,
            'first 800 scientific cases differ from new cohort')
    rows = [strict_json(line) for line in
            (old_round / 'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    expected_ids = {case['case_id'] for case in cases}
    require(len(rows) == 800 and {row['case'] for row in rows} == expected_ids,
            'old progress is incomplete or contains duplicate/unexpected cases')
    require({path.stem for path in old_round.glob('*.npz')} == expected_ids,
            'old NPZ set differs from progress')
    for row in rows:
        require(file_sha256(old_round / (row['case'] + '.npz')) == row['sha256'],
                'old case SHA-256 differs: ' + row['case'])
    timing_path = OLD / 'seed_17/round_00_timing.jsonl'
    timing = [strict_json(line) for line in timing_path.read_text(encoding='utf-8').splitlines()]
    require(len(timing) == 1 and timing[0]['phase'] == 'collection' and
            timing[0]['seconds'] > 0, 'old collection timing differs')

    cfg = config.load()
    model = SOURCE / p['teacher_model']
    old_models = old_manifest['models']
    require(set(old_models) == {'drag_model'} and
            old_models['drag_model']['file_sha256'] == file_sha256(model),
            'teacher model bytes differ')
    metadata = dict(seeds=[80000, 80399],
                    planner=old_manifest['collection']['planner'],
                    actor=old_manifest['collection']['actor'])
    require(metadata['actor'] == {'kind': 'planner'} and
            metadata['planner']['certifier_q_margin'] == p['certifier_q_margin'],
            'teacher actor or q margin differs')
    new_manifest = collection_manifest(SOURCE, cfg, cases, 'collect', metadata,
                                       old_models, p['workers'])
    for key in ('schema', 'stage', 'models', 'resolved_config', 'config_sha256',
                'dependencies', 'target_region', 'runtime', 'configured_workers'):
        require(old_manifest[key] == new_manifest[key],
                'scientific/runtime collection field differs: ' + key)
    require(old_manifest['source']['sha256'] == new_manifest['source']['sha256'] and
            old_manifest['source']['files'] == new_manifest['source']['files'] and
            new_manifest['source']['source_clean'],
            'scientific source files differ')
    require(old_manifest['collection']['planner'] == metadata['planner'] and
            old_manifest['collection']['actor'] == metadata['actor'],
            'teacher metadata differs')

    new_identity = driver.open_run(NEW, p)
    require(new_identity['source_commit'] == NEW_COMMIT,
            'new top-level identity differs')
    new_round.mkdir(parents=True, exist_ok=False)
    driver.write_json(new_round / 'collection_manifest.json', new_manifest)
    for row in rows:
        src = old_round / (row['case'] + '.npz')
        dst = new_round / src.name
        shutil.copyfile(src, dst)
        require(file_sha256(dst) == row['sha256'], 'copied NPZ hash differs: ' + row['case'])
    shutil.copyfile(old_round / 'progress.jsonl', new_round / 'progress.jsonl')
    shutil.copyfile(timing_path, NEW / 'seed_17/round_00_timing.jsonl')
    require(file_sha256(old_round / 'progress.jsonl') ==
            file_sha256(new_round / 'progress.jsonl'), 'copied progress bytes differ')
    provenance = dict(schema='v4r-r0-400-case-migration/1',
                      old_source_commit=OLD_COMMIT, new_source_commit=NEW_COMMIT,
                      old_identity_sha256=file_sha256(OLD / 'identity.json'),
                      new_identity_sha256=file_sha256(NEW / 'identity.json'),
                      old_manifest_sha256=file_sha256(old_round / 'collection_manifest.json'),
                      new_manifest_sha256=file_sha256(new_round / 'collection_manifest.json'),
                      progress_sha256=file_sha256(new_round / 'progress.jsonl'),
                      timing_sha256=file_sha256(NEW / 'seed_17/round_00_timing.jsonl'),
                      case_ids_sha256=content_hash(sorted(expected_ids)),
                      copied_cases=len(rows), rerun_cases=0,
                      note='Exact first-400 scenario inputs, unchanged scientific source, '
                           'model, runtime and per-file SHA-256 verified before copy.')
    driver.write_json(new_round / 'migration_provenance.json', provenance)
    command = [sys.executable, '-B', str(SOURCE / 'scripts/v4r_learned_drag.py'),
               'collect', '--seeds', '80000', '80399', '--model', str(model),
               '--certifier-q-margin', str(p['certifier_q_margin']),
               '--out', str(new_round), '--workers', str(p['workers']), '--resume']
    subprocess.run(command, cwd=SOURCE, check=True)
    index = driver.read_json(new_round / 'index.json')
    require(len(index['flights']) == 800 and
            {row['case'] for row in index['flights']} == expected_ids,
            'new R0 index has wrong denominator')
    verify_collection_index(index, new_round, 'collect')
    print('R0_MIGRATION_VERIFIED', len(rows), 'cases; zero rerun', flush=True)


if __name__ == '__main__':
    main()
