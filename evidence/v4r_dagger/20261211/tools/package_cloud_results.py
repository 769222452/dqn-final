"""Archive existing stopped experiment artifacts; never run scientific code."""
import hashlib
import json
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

BASE = Path('/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203')
OPS = BASE / 'deployment/full_flight_dagger_400_20261210'
DIAG = BASE / 'deployment/cert_diag_v12_20261211'
SOURCE = BASE / 'incoming/full_flight_dagger_400_source_20261210'
OUT = BASE / 'deployment/results_export_20261211'
FROZEN = '28b6f936a2d9f42debf56e15c57ea53a8ec78c5b'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def main():
    assert (OPS / 'STOP').is_file()
    assert (OPS / 'expected_commit').read_text().strip() == FROZEN
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(SOURCE)).decode().strip() == FROZEN
    assert not (OPS / 'results/seed_17/generation_13.json').exists()
    assert (OPS / 'results/seed_17/round_12/progress.jsonl').stat().st_size == 0
    queue = subprocess.check_output(['squeue', '-u', 't6s012851', '-h', '-o', '%i %T %j']).decode()
    assert not queue.strip(), 'Cloud queue is no longer empty; do not take an inconsistent snapshot.'
    OUT.mkdir(exist_ok=True)
    inventory = []
    groups = {'training_rounds_00_05.zip': [], 'training_rounds_06_12.zip': [],
              'models_development_operations.zip': [], 'diagnostic_replay_original.zip': []}
    for f in sorted((OPS / 'results').rglob('*')):
        if not f.is_file():
            continue
        rel = f.relative_to(OPS).as_posix()
        leaf = f.relative_to(OPS / 'results/seed_17').parts if 'seed_17' in f.parts else ()
        if leaf and leaf[0].startswith('round_'):
            number = int(leaf[0][6:8])
            key = 'training_rounds_00_05.zip' if number < 6 else 'training_rounds_06_12.zip'
        else:
            key = 'models_development_operations.zip'
        groups[key].append((f, rel))
    for f in sorted(OPS.iterdir()):
        if f.is_file():
            groups['models_development_operations.zip'].append((f, 'operations/' + f.name))
    for f in sorted(DIAG.rglob('*')):
        if f.is_file():
            groups['diagnostic_replay_original.zip'].append((f, 'diagnostic/' + f.relative_to(DIAG).as_posix()))
    docs = ['experiments/v4r/full_dagger_convergence_20261210/PROTOCOL.md',
            'experiments/v4r/full_dagger_convergence_20261210/protocol.json',
            'experiments/v4r/full_dagger_convergence_20261210/README.md',
            'configs/v4r_decision_restart_s23.yaml']
    for name in docs:
        f = SOURCE / name
        assert f.is_file(), name
        groups['models_development_operations.zip'].append((f, 'frozen_source/' + name))
    archives = []
    for name, entries in groups.items():
        dest = OUT / name
        with zipfile.ZipFile(str(dest), 'x', zipfile.ZIP_DEFLATED) as z:
            for src, member in entries:
                assert not src.is_symlink(), str(src)
                stat = src.stat()
                data = src.read_bytes()
                assert stat.st_size == len(data) and stat.st_mtime == src.stat().st_mtime
                z.writestr(member, data)
                inventory.append({'archive': name, 'path': member, 'bytes': len(data), 'sha256': sha(data)})
        assert dest.stat().st_size < 100 * 1024**2, 'Archive exceeds GitHub file size limit'
        archives.append({'name': name, 'bytes': dest.stat().st_size, 'sha256': sha(dest.read_bytes()), 'files': len(entries)})
    account = subprocess.check_output(['sacct', '-j', '39439466,39454620', '-X', '--format=JobID,State,Start,End,Elapsed,AllocCPUS,ExitCode', '-P']).decode()
    manifest = {'schema': 'v4r-stopped-results-export-v1',
                'snapshot_utc': datetime.now(timezone.utc).isoformat(),
                'frozen_scientific_commit': FROZEN,
                'source_status_porcelain': subprocess.check_output(['git', 'status', '--porcelain'], cwd=str(SOURCE)).decode(),
                'cloud_queue': queue, 'slurm_accounting': account,
                'stop_reason': 'USER_REQUESTED_STOP', 'available_training_seeds': [17],
                'planned_five_seed_protocol_completed': False,
                'completed_generations': 12, 'final_test_opened': False,
                'round_12_is_unstarted_partial_metadata': True,
                'archives': archives, 'files': inventory}
    with (OUT / 'cloud_manifest.json').open('x') as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=True)
        handle.write('\n')
    print(json.dumps({'output': str(OUT), 'archives': archives, 'files': len(inventory),
                      'manifest_sha256': sha((OUT / 'cloud_manifest.json').read_bytes())}, indent=2))

if __name__ == '__main__':
    main()
