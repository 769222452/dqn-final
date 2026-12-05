"""Explicit runtime and immutable identities for the retraining experiment."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
SNAPSHOT = 'data/geometry_f8d2000b'
START = 'ladder_00000'
START_DISPLAY = 'G42'
EXCLUDED = ('F8D_01351', 'F8D_00081')

def allowed_ids():
    return json.loads((ROOT/'experiments/conference_300s_g42/allowed_geometry_ids.json').read_text())
MISSION = 'configs/mission_300s.yaml'
MISSION_S = 300.

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()

def source_revision():
    frozen = os.environ.get('CONFERENCE_SOURCE_COMMIT')
    if frozen:
        if len(frozen) != 40 or any(c not in '0123456789abcdef' for c in frozen):
            raise ValueError('Invalid frozen source commit')
        return frozen
    return subprocess.check_output(['git', '-c', 'safe.directory='+ROOT.as_posix(),
                                    'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()

def runtime(model_path, fixed=False, primary='surrogate'):
    from certified_flight.build import runtime_config
    from certified_flight.objectives import objective_runtime_config
    model = Path(model_path).resolve()
    cfg = objective_runtime_config(runtime_config(), 'aligned', surrogate=str(model),
            qualification=str(model.parent/'qualification'/'AB_metrics.json'),
            safety_variant='minimal_first')
    p = cfg['physical']
    p['mission'] = MISSION
    p['snapshot'], p['start_geometry'], p['primary_controller'] = SNAPSHOT, START, primary
    p['allowed_geometry_ids'] = allowed_ids()
    if fixed:
        p['allowed_geometry_ids'] = [START]
    if p['transition']['duration_s'] != 8. or not cfg['safety_options']['lookahead_enabled'] or \
            cfg['safety_options']['lookahead_horizon_s'] != 30.:
        raise ValueError('Frozen physical protections changed')
    snapshot = json.loads((ROOT/SNAPSHOT/'manifest.json').read_text(encoding='utf-8'))
    meta = json.loads(model.with_suffix('.json').read_text(encoding='utf-8'))
    if meta['mission_sha256'] != sha256(ROOT/MISSION):
        raise ValueError('Model belongs to a different mission; fresh 300 s training required')
    if snapshot['geometry_count'] != 2091 or meta['snapshot_sha256'] != sha256(ROOT/SNAPSHOT/'manifest.json'):
        raise ValueError('Model/snapshot identity mismatch')
    if meta.get('candidate_count') != 2089 or meta.get('candidate_ids_sha256') != canonical_hash(allowed_ids()):
        raise ValueError('Model belongs to another allowed candidate set')
    if meta.get('physical', {}).get('start_geometry') != START:
        raise ValueError('Model belongs to another initial-geometry experiment; fresh G42 qualification required')
    return cfg

def identity(protocol_path, scenarios_path, model_path=None, config=None):
    """Bind exact source, configuration, data, weights and evaluation split."""
    protocol = json.loads(Path(protocol_path).read_text(encoding='utf-8'))
    if protocol.get('start_geometry') != START or protocol.get('start_geometry_display') != START_DISPLAY:
        raise ValueError('Protocol does not specify the verified G42 baseline')
    paths = []
    for folder in ('src', 'configs', 'experiments/conference_300s_g42'):
        paths += [p for p in (ROOT/folder).rglob('*') if p.is_file() and
                  p.suffix in ('.py', '.json', '.yaml', '.yml') and '__pycache__' not in p.parts]
    paths += [ROOT/'requirements.txt', ROOT/'data/SHA256SUMS', ROOT/'data/initial_state.json', ROOT/SNAPSHOT/'manifest.json',
              ROOT/SNAPSHOT/'aerodynamics'/'p2_grid.npz']
    paths += list((ROOT/'experiments/conference_300s_g42/provenance').glob('*'))
    files = {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(set(paths))}
    result = {'schema':'conference-retrain-identity/1', 'source_commit':source_revision(),
              'files':files, 'protocol_sha256':sha256(protocol_path),
              'scenarios_sha256':sha256(scenarios_path), 'runtime':config,
              'numeric_environment':{'python':platform.python_version(),
                  'platform':platform.platform(),
                  'packages':{name:importlib.metadata.version(name)
                              for name in ('numpy','scipy','casadi','PyYAML')},
                  'environment':{name:os.environ.get(name) for name in
                      ('CERTIFIED_FLIGHT_REQUIRE_COMPILED','CERTIFIED_FLIGHT_CODEGEN','CERTIFIED_FLIGHT_CC',
                       'CC','CFLAGS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}}}
    if model_path is not None:
        model = Path(model_path)
        result['model_sha256'] = sha256(model)
        result['model_metadata_sha256'] = sha256(model.with_suffix('.json'))
        q = model.parent/'qualification'/'AB_metrics.json'
        result['qualification_sha256'] = sha256(q)
        result['qualification_manifest_sha256'] = sha256(q.with_name('manifest.json'))
    result['identity_sha256'] = canonical_hash(result)
    return result

experiment_identity = identity

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def bind_identity(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != value:
            raise ValueError('Existing run identity differs: '+str(path))
    else:
        write_json(path, value)
