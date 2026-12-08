"""Content identities and immutable, resumable records for the plan experiment.

Unlike the old JSONL cache, one recorded plan never completes a sixteen-plan
state. Each item is atomically committed and verified before it is reused.
Failure records are evidence, not invented rewards: a fully accounted state
may still be unusable for fitting, and both counts remain visible.
"""
from __future__ import annotations

import dataclasses
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time
from collections.abc import Mapping


SCHEMA = 'plan-experiment/1'
RECORD_SCHEMA = 'plan-record/1'
TERMINAL_STATUSES = frozenset({'completed', 'unreachable', 'numerical_failure', 'execution_failure'})
SOURCE_ROOTS = ('src', 'configs', 'scripts', 'tests')
RUNTIME_PACKAGES = ('numpy', 'scipy', 'casadi', 'PyYAML', 'scikit-learn', 'numba', 'matplotlib')
THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


class IdentityMismatch(RuntimeError):
    """Existing evidence belongs to a different experiment or has changed."""


class IncompleteLabels(RuntimeError):
    """A state does not have all required, usable plan outcomes."""


def json_value(value):
    """Canonical data conversion; never use repr() to guess object identity."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return json_value(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        if any(not isinstance(k, (str, int)) for k in value):
            raise TypeError('Identity mappings need string or integer keys')
        keys = [str(k) for k in value]
        if len(set(keys)) != len(keys):
            raise ValueError('Identity mapping keys collide after string conversion')
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, Path):
        return value.as_posix()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            # Preserve the distinction in diagnostic and threshold records without
            # writing non-standard JSON NaN/Infinity tokens.
            return {'__nonfinite_float__': 'nan' if math.isnan(value) else ('inf' if value > 0 else '-inf')}
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        b = bytes(value)
        return {'__bytes_sha256__': hashlib.sha256(b).hexdigest(), 'length': len(b)}
    # NumPy is optional for this module's disk/integrity operations.
    if type(value).__module__.startswith('numpy'):
        if hasattr(value, 'tolist'):
            return json_value(value.tolist())
        if hasattr(value, 'item'):
            return json_value(value.item())
    raise TypeError(f'Unsupported identity value: {type(value).__module__}.{type(value).__qualname__}')


def canonical_bytes(value):
    return json.dumps(json_value(value), sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def content_hash(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def snapshot_hash(snapshot):
    """Hash a complete exported state or its serialized bytes, not a partial x/t."""
    return content_hash({'snapshot': snapshot})


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _root_path(root, value):
    p = Path(value)
    p = p.resolve() if p.is_absolute() else (root/p).resolve()
    if not p.is_relative_to(root):
        raise ValueError(f'Experiment input escapes repository: {value}')
    if not p.exists():
        raise FileNotFoundError(f'Experiment input is missing: {p}')
    return p


def file_manifest(root, paths):
    """Hash files and complete referenced directories, including untracked assets."""
    root = Path(root).resolve()
    files = set()
    for name in paths:
        p = _root_path(root, name)
        if p.is_file():
            files.add(p)
        else:
            files.update(f for f in p.rglob('*') if f.is_file() and '__pycache__' not in f.parts)
    out = {}
    for p in sorted(files):
        if not p.resolve().is_relative_to(root):
            raise ValueError(f'Input symlink escapes repository: {p}')
        out[p.relative_to(root).as_posix()] = {'sha256': file_sha256(p), 'bytes': p.stat().st_size}
    return out


def _git(root, *args):
    result = subprocess.run(['git', '-c', f'safe.directory={root.as_posix()}', *args], cwd=root,
                            capture_output=True, text=True, encoding='utf-8', errors='replace', check=False)
    if result.returncode:
        raise RuntimeError(f'git {args[0]} failed: {result.stderr.strip()}')
    return result.stdout.strip()


def source_identity(root):
    root = Path(root).resolve()
    paths = [name for name in SOURCE_ROOTS if (root/name).exists()]
    paths += [name for name in ('requirements.txt', 'pyproject.toml', 'setup.cfg', 'pytest.ini')
              if (root/name).is_file()]
    files = file_manifest(root, paths)
    # Ignore compiled bytecode and result files generated below src by libraries.
    files = {p: v for p, v in files.items() if not p.endswith(('.pyc', '.pyo', '.nbc', '.nbi'))}
    status = _git(root, 'status', '--porcelain=v1', '--untracked-files=all', '--', *paths)
    return {'commit': _git(root, 'rev-parse', 'HEAD'),
            'tree': _git(root, 'rev-parse', 'HEAD^{tree}'),
            'source_clean': not bool(status), 'source_status': status.splitlines(),
            'files': files, 'sha256': content_hash(files)}


def runtime_versions():
    versions = {}
    for name in RUNTIME_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'python': platform.python_version(), 'implementation': platform.python_implementation(),
            'platform': platform.platform(), 'machine': platform.machine(),
            'packages': versions, 'thread_environment': {k: os.environ.get(k) for k in THREAD_ENV},
            'execution_environment': {k: os.environ.get(k) for k in
                                      ('TARGET_RL_LIBRARY', 'CF_RUNTIME', 'AOA_OBJECTIVE',
                                       'AOA_SURROGATE', 'AOA_SAFETY_VARIANT')}}


def _load_document(path):
    if path.suffix.lower() == '.json':
        return json.loads(path.read_text(encoding='utf-8'))
    import yaml
    return yaml.safe_load(path.read_text(encoding='utf-8'))


def _document_references(value):
    """Repository-relative asset references in resolved physical config documents."""
    if isinstance(value, Mapping):
        for child in value.values():
            yield from _document_references(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _document_references(child)
    elif isinstance(value, str) and value.replace('\\', '/').startswith(('data/', 'configs/')):
        yield value


def dependency_manifest(cfg, root, *, active_only=False):
    """Hash actual physical inputs, not just hashes asserted by config strings."""
    root = Path(root).resolve()
    # Inactive historical libraries may intentionally be absent. Resolve the
    # actual library override exactly as config.library_name does, then follow
    # only that library's paths. The full config is still stored in the identity.
    aero = cfg.get('aero', {})
    libraries = aero.get('libraries', {})
    active = os.environ.get('TARGET_RL_LIBRARY') or aero.get('active')
    if active not in libraries:
        raise ValueError(f'Unknown active aerodynamic library: {active}')
    resolved = dict(cfg, aero=dict(aero, libraries={active: libraries[active]}))
    refs = set(_document_references(resolved))
    runtime = cfg.get('chain', {}).get('runtime')
    if not runtime:
        raise ValueError('Certified plan experiment needs chain.runtime')
    refs.add(runtime)
    rt = _load_document(_root_path(root, runtime))
    safety = rt.get('safety_options', {})
    active_options = dict(safety)
    if active_only and safety.get('lookahead_enabled') is False:
        # Keep the original runtime in the identity; only active references are opened.
        active_options.pop('lookahead_qualification_report', None)
    refs.update(_document_references(dict(rt, safety_options=active_options)))
    qualification = active_options.get('lookahead_qualification_report')
    if qualification:
        report = _root_path(root, qualification)
        qualification_manifest = report.parent/'manifest.json'
        if not qualification_manifest.is_file():
            raise FileNotFoundError(f'Lookahead qualification manifest missing: {qualification_manifest}')
        refs.add(qualification_manifest.relative_to(root).as_posix())
    snapshot = _root_path(root, rt['physical']['snapshot'])
    # The candidate file is not in the snapshot's original manifest, but changes
    # generator choices and therefore is mandatory here.
    mode = rt['physical'].get('candidate_mode', 'file')
    if not active_only or mode == 'file':
        refs.add((snapshot/'generator_candidates.json').relative_to(root).as_posix())
    surrogate = _root_path(root, rt['surrogate'])
    refs.add(surrogate.with_suffix('.json').relative_to(root).as_posix())
    if (root/'data/SHA256SUMS').is_file():
        refs.add('data/SHA256SUMS')
    # Follow the files consumed by Mission, rather than recursively treating
    # every historical provenance string (or unused synthetic-aero option) as
    # a live dependency. The source manifest separately hashes all config files.
    mission = _load_document(_root_path(root, rt['physical']['mission']))
    if active_only:
        refs.update([mission['initial_state']['source'], mission['model']['atmosphere'],
                     mission['model']['vehicle_limits_and_heat_proxy'], mission['model']['teacher_dynamic_profile']])
    else:
        refs.update(_document_references(mission))
    files = file_manifest(root, refs)
    # Assert explicitly declared model/table hashes, rather than assigning a
    # new identity to an accidentally corrupted input and proceeding.
    declared = {}
    for lib in (libraries[active],):
        paths = lib.get('path', lib.get('paths'))
        sums = lib.get('sha256')
        if paths is not None and sums is not None:
            paths = paths if isinstance(paths, list) else [paths]
            sums = sums if isinstance(sums, list) else [sums]
            if len(paths) != len(sums):
                raise ValueError('Aero path/hash count mismatch')
            declared.update(zip(paths, sums))
    if rt.get('model_sha256'):
        # This is the model file digest, also verified by SurrogateController.
        declared[rt['surrogate']] = rt['model_sha256']
    for rel, expected in declared.items():
        p = _root_path(root, rel)
        actual = files[p.relative_to(root).as_posix()]['sha256']
        if actual != expected:
            raise IdentityMismatch(f'Declared input SHA256 does not match: {rel}')
    candidates = _load_document(snapshot/'generator_candidates.json') if not active_only or mode == 'file' else None
    snap_manifest = _load_document(snapshot/'manifest.json')
    for item in snap_manifest.get('files', []):
        p = (snapshot/item['path']).resolve()
        if not p.is_relative_to(snapshot):
            raise ValueError('Snapshot manifest path escapes its directory')
        record = files.get(p.relative_to(root).as_posix())
        if record is None or record['sha256'] != item['sha256']:
            raise IdentityMismatch(f'Snapshot input SHA256 does not match: {item["path"]}')
    if mode == 'all':
        effective_candidates = list(snap_manifest['geometry_ids'])
        if len(effective_candidates) != 2091 or len(set(effective_candidates)) != 2091:
            raise IdentityMismatch('Full candidate mode needs exactly 2091 unique geometry IDs')
    elif mode == 'file':
        effective_candidates = list(candidates['geometry_ids'])
    else:
        raise ValueError('Unknown candidate mode: '+str(mode))
    return {'files': files, 'sha256': content_hash(files), 'runtime': rt,
            'candidate_mode': mode, 'candidate_count': len(effective_candidates),
            'candidate_geometry_ids': effective_candidates,
            'geometry_count': snap_manifest['geometry_count']}


def build_experiment_identity(cfg, plans, training_cases, acceptance_cases, protocol=None, root=None,
                              resources=None, extra_paths=(), require_clean=True):
    """Freeze resolved inputs before sampling. Changing any part changes the ID.

    ``resources`` records the chosen process count and measured CPU/RAM limits;
    it matters because certification has wall-clock budgets. Case lists contain
    complete disturbance/target data (e.g. train.case_to_json), not seed names.
    """
    root = Path(root or Path(__file__).resolve().parents[2]).resolve()
    source = source_identity(root)
    if require_clean and not source['source_clean']:
        raise IdentityMismatch('Commit the source/config changes before formal sampling: ' +
                               '; '.join(source['source_status']))
    payload = {'schema': SCHEMA, 'source': source, 'resolved_config': json_value(cfg),
               'dependencies': dependency_manifest(cfg, root), 'plans': json_value(plans),
               'training_cases': json_value(training_cases), 'acceptance_cases': json_value(acceptance_cases),
               'protocol': json_value(protocol or {}), 'runtime': runtime_versions(),
               'resources': json_value(resources or {}), 'extra_files': file_manifest(root, extra_paths)}
    return {**payload, 'id': content_hash(payload)}


def verify_identity(manifest):
    payload = {k: v for k, v in manifest.items() if k != 'id'}
    if manifest.get('schema') != SCHEMA or manifest.get('id') != content_hash(payload):
        raise IdentityMismatch('Experiment identity is malformed or has been modified')
    return manifest['id']


def selector_identity(manifest, selector):
    """Bind every serialized weight, normalization value, input, plan and gate."""
    return content_hash({'experiment': verify_identity(manifest), 'selector': selector})


def _write_once(path, value):
    """Publish a complete UTF-8 JSON file without overwriting prior evidence.

    A unique temporary file is fsynced before the final rename. Windows rename
    refuses an existing destination; on POSIX hard-link publication provides
    the same no-overwrite guarantee. An abandoned .tmp after a crash is ignored.
    """
    path = Path(path)
    expected = json_value(value)
    if path.exists():
        actual = json.loads(path.read_text(encoding='utf-8'))
        if canonical_bytes(actual) != canonical_bytes(expected):
            raise IdentityMismatch(f'Refusing to overwrite different evidence: {path}')
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix='.'+path.name+'.', suffix='.tmp', dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(json.dumps(expected, sort_keys=True, ensure_ascii=False, indent=2,
                                    allow_nan=False).encode('utf-8')+b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        try:
            if os.name == 'nt':
                os.rename(tmp, path)
            else:
                os.link(tmp, path)
        except FileExistsError:
            actual = json.loads(path.read_text(encoding='utf-8'))
            if canonical_bytes(actual) != canonical_bytes(expected):
                raise IdentityMismatch(f'Concurrent different evidence: {path}')
            return False
        return True
    finally:
        if tmp.exists():
            tmp.unlink()  # only this call's private, never-published temporary file


def freeze_identity(path, manifest):
    verify_identity(manifest)
    return _write_once(path, manifest)


def _valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


@contextmanager
def _store_initialization_lock(folder):
    """Serialize first publication across processes without trusting a temp file.

    The lock sits next to the store, so a worker can never mistake it for an
    unidentified result inside a newly created store directory. OS locks are
    released on process death; the lock file itself is retained as evidence.
    """
    folder = Path(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    lock_path = folder.parent/('.'+folder.name+'.init.lock')
    with lock_path.open('a+b') as stream:
        if lock_path.stat().st_size == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            deadline = time.monotonic()+120.0
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f'Timed out initializing plan store: {folder}') from exc
                    time.sleep(.05)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _identity_temp_only(folder):
    """An abandoned, unpublished identity temp is not an unknown result."""
    for entry in Path(folder).iterdir():
        name = entry.name
        if (not entry.is_file() or entry.is_symlink() or
                not name.startswith('.identity.json.') or not name.endswith('.tmp') or
                len(name) <= len('.identity.json..tmp')):
            return False
    return True


class PlanStore:
    """Immutable plan labels and generic deployment outcomes under one identity."""
    def __init__(self, folder, manifest, plan_count=16):
        self.folder = Path(folder)
        self.manifest = json_value(manifest)
        self.identity = verify_identity(self.manifest)
        self.plan_count = int(plan_count)
        if self.plan_count <= 0 or self.plan_count != plan_count:
            raise ValueError('Invalid plan count')
        frozen = self.folder/'identity.json'
        with _store_initialization_lock(self.folder):
            if (self.folder.exists() and not frozen.exists() and
                    any(self.folder.iterdir()) and not _identity_temp_only(self.folder)):
                raise IdentityMismatch(f'Nonempty output has no experiment identity: {self.folder}')
            freeze_identity(frozen, self.manifest)
            _write_once(self.folder/'store.json', {'schema': RECORD_SCHEMA, 'identity': self.identity,
                                                 'plan_count': self.plan_count})

    @staticmethod
    def _state_key(case, t):
        if not isinstance(case, (int, str)) or isinstance(case, bool):
            raise TypeError('Case ID must be an integer or string')
        t = float(t)
        if not math.isfinite(t) or t < 0:
            raise ValueError('Decision time must be finite and nonnegative')
        return content_hash({'case': case, 't': t})

    def state_dir(self, case, t):
        return self.folder/'states'/self._state_key(case, t)

    def register_state(self, case, t, state_hash, **metadata):
        if not _valid_hash(state_hash):
            raise ValueError('A full snapshot SHA256 is required')
        reserved = {'schema', 'identity', 'case', 't', 'snapshot_hash', 'expected_plans'}
        if reserved.intersection(metadata):
            raise ValueError('Reserved state metadata key')
        value = {'schema': RECORD_SCHEMA, 'identity': self.identity, 'case': case, 't': float(t),
                 'snapshot_hash': state_hash, 'expected_plans': list(range(self.plan_count)), **metadata}
        value['state_sha256'] = content_hash(value)
        return _write_once(self.state_dir(case, t)/'state.json', value)

    def read_state(self, case, t):
        path = self.state_dir(case, t)/'state.json'
        if not path.is_file():
            raise IncompleteLabels(f'Unregistered state: case={case}, t={t}')
        value = json.loads(path.read_text(encoding='utf-8'))
        if (value.get('identity') != self.identity or value.get('case') != case or value.get('t') != float(t)
                or value.get('expected_plans') != list(range(self.plan_count))
                or not _valid_hash(value.get('snapshot_hash'))
                or value.get('state_sha256') != content_hash({k: v for k, v in value.items() if k != 'state_sha256'})):
            raise IdentityMismatch(f'State header mismatch: {path}')
        return value

    def _plan_path(self, case, t, plan):
        if isinstance(plan, bool) or int(plan) != plan or not 0 <= plan < self.plan_count:
            raise ValueError(f'Plan must be in [0, {self.plan_count-1}]')
        return self.state_dir(case, t)/f'plan_{int(plan):02d}.json'

    def write_plan(self, case, t, plan, row, status='completed'):
        if status not in TERMINAL_STATUSES:
            raise ValueError(f'Only terminal evidence is committed; invalid status {status!r}')
        state = self.read_state(case, t)
        row = json_value(row)
        for key, expected in (('case', case), ('t', float(t)), ('plan', plan)):
            if key in row and row[key] != expected:
                raise IdentityMismatch(f'Label {key} disagrees with its record key')
        value = {'schema': RECORD_SCHEMA, 'identity': self.identity, 'case': case, 't': float(t),
                 'plan': int(plan), 'snapshot_hash': state['snapshot_hash'], 'status': status,
                 'row': row, 'row_sha256': content_hash(row)}
        return _write_once(self._plan_path(case, t, plan), value)

    def read_plan(self, case, t, plan):
        state = self.read_state(case, t)
        path = self._plan_path(case, t, plan)
        if not path.is_file():
            return None
        value = json.loads(path.read_text(encoding='utf-8'))
        if (value.get('schema') != RECORD_SCHEMA or value.get('identity') != self.identity or
                value.get('case') != case or value.get('t') != float(t) or value.get('plan') != plan or
                value.get('snapshot_hash') != state['snapshot_hash'] or value.get('status') not in TERMINAL_STATUSES or
                value.get('row_sha256') != content_hash(value.get('row'))):
            raise IdentityMismatch(f'Plan record failed verification: {path}')
        return value

    def missing_plans(self, case, t):
        if not (self.state_dir(case, t)/'state.json').exists():
            return list(range(self.plan_count))
        return [p for p in range(self.plan_count) if self.read_plan(case, t, p) is None]

    def state_status(self, case, t):
        records = [self.read_plan(case, t, p) for p in range(self.plan_count)]
        counts = {status: sum(r is not None and r['status'] == status for r in records)
                  for status in sorted(TERMINAL_STATUSES)}
        missing = [p for p, r in enumerate(records) if r is None]
        return {'case': case, 't': float(t), 'expected': self.plan_count,
                'recorded': self.plan_count-len(missing), 'missing_plans': missing,
                'status_counts': counts, 'accounted_complete': not missing,
                'labels_complete': counts['completed'] == self.plan_count}

    def states(self):
        result = []
        for path in sorted((self.folder/'states').glob('*/state.json')):
            data = json.loads(path.read_text(encoding='utf-8'))
            state = self.read_state(data['case'], data['t'])
            if path.parent.name != self._state_key(state['case'], state['t']):
                raise IdentityMismatch(f'State directory/key mismatch: {path}')
            result.append(state)
        return sorted(result, key=lambda s: (str(s['case']), s['t']))

    def rows(self, require_complete=True):
        """Return all evidence rows; fail, never drop partial/error states silently.

        With require_complete=False each row includes record_status, so callers
        can tabulate missing/error counts explicitly before deciding fit eligibility.
        """
        rows = []
        for state in self.states():
            c, t = state['case'], state['t']
            stat = self.state_status(c, t)
            if require_complete and not stat['labels_complete']:
                raise IncompleteLabels(f'Not 16 usable outcomes: {stat}')
            for p in range(self.plan_count):
                value = self.read_plan(c, t, p)
                if value is not None:
                    rows.append({**value['row'], 'case': c, 't': t, 'plan': p,
                                 'snapshot_hash': value['snapshot_hash'], 'record_status': value['status']})
        return rows

    def write_result(self, namespace, key, result, dependency_identity=None):
        """Generic immutable fit/deployment artifact; include complete selector hash."""
        if not namespace or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in namespace):
            raise ValueError('Unsafe result namespace')
        value = {'schema': RECORD_SCHEMA, 'identity': self.identity, 'key': json_value(key),
                 'dependency_identity': dependency_identity, 'result': json_value(result),
                 'result_sha256': content_hash(result)}
        path = self.folder/'results'/namespace/(content_hash(key)+'.json')
        return _write_once(path, value)

    def read_result(self, namespace, key, dependency_identity=None):
        if not namespace or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in namespace):
            raise ValueError('Unsafe result namespace')
        path = self.folder/'results'/namespace/(content_hash(key)+'.json')
        if not path.is_file():
            return None
        value = json.loads(path.read_text(encoding='utf-8'))
        if (value.get('schema') != RECORD_SCHEMA or value.get('identity') != self.identity or
                canonical_bytes(value.get('key')) != canonical_bytes(key) or
                value.get('dependency_identity') != dependency_identity or
                value.get('result_sha256') != content_hash(value.get('result'))):
            raise IdentityMismatch(f'Result identity mismatch: {path}')
        return value['result']
