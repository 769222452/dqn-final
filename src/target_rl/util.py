"""JSON helpers and the bootstrap confidence interval."""
import json
import os
from pathlib import Path

import numpy as np


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return _jsonable(v.tolist())
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def save_json(path, value):
    """Atomic JSON write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.'+path.name+'.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(_jsonable(value), f, indent=1, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def cluster_bootstrap_ci(values_by_cluster, level=.95, resamples=10000, seed=0):
    """Percentile CI of the mean over clusters (each cluster: list of paired differences), resampling clusters."""
    cl = [np.asarray(v, float) for v in values_by_cluster if len(v)]
    sums = np.array([v.sum() for v in cl])
    ns = np.array([len(v) for v in cl])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cl), (resamples, len(cl)))
    means = sums[idx].sum(1)/ns[idx].sum(1)
    return [float(np.quantile(means, (1-level)/2)), float(np.quantile(means, (1+level)/2))]


def identity_hash(*parts):
    """SHA-256 of a JSON rendering of the parts (sorted keys); used to tie a result to everything that produced it."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str, separators=(',', ':')).encode()).hexdigest()


def code_fingerprint():
    """SHA-256 over the source of the packages that fly and train (target_rl, certified_flight)."""
    import hashlib
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for pkg in ('target_rl', 'certified_flight', 'morphing_waverider'):
        for f in sorted((root/pkg).rglob('*.py')):
            h.update(str(f.relative_to(root)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def run_identity(cfg):
    """Identity of a run setting: the resolved configuration, the chain runtime file (incl. the surrogate hash) when the chain
    flies, the generator candidate set, and the code fingerprint."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    extra = {}
    chain = cfg.get('chain')
    if chain:
        rt = root/chain['runtime']
        extra['runtime'] = rt.read_text(encoding='utf-8') if rt.exists() else None
        import json
        try:
            snap = json.loads(rt.read_text(encoding='utf-8'))['physical']['snapshot']
            cand = root/snap/'generator_candidates.json'
            extra['candidates'] = cand.read_text(encoding='utf-8') if cand.exists() else None
        except (OSError, KeyError, ValueError):
            pass
    return identity_hash(cfg, extra, code_fingerprint())
