"""The same effective V4R environment must survive a new Python process."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from target_rl import config
from target_rl.plan_identity import runtime_versions
from target_rl.v4r.identity import normalize_runtime_environment


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setenv('TARGET_RL_CONFIG', 'configs/v4r_full.yaml')
    for name in ('CF_RUNTIME', 'TARGET_RL_LIBRARY', 'AOA_OBJECTIVE',
                 'AOA_SURROGATE', 'AOA_SAFETY_VARIANT'):
        monkeypatch.delenv(name, raising=False)
    config.load.cache_clear()
    yield config.load()
    config.load.cache_clear()


def test_effective_runtime_is_stable_before_and_after_core_side_effect(cfg, monkeypatch):
    resolved = normalize_runtime_environment(cfg)
    assert resolved['CF_RUNTIME'] == cfg['chain']['runtime']
    before = runtime_versions()['execution_environment']
    # chain.core historically writes precisely this value on first use.
    monkeypatch.setenv('CF_RUNTIME', cfg['chain']['runtime'])
    after = runtime_versions()['execution_environment']
    assert before == after
    assert before['TARGET_RL_LIBRARY'] == cfg['aero']['active']


def test_equivalent_runtime_path_canonicalizes_but_conflicts_fail(cfg, monkeypatch):
    same = config.ROOT/cfg['chain']['runtime']
    monkeypatch.setenv('CF_RUNTIME', str(same))
    assert normalize_runtime_environment(cfg)['CF_RUNTIME'] == cfg['chain']['runtime']
    monkeypatch.setenv('CF_RUNTIME', 'configs/runtime_v4c.json')
    with pytest.raises(ValueError, match='CF_RUNTIME conflicts'):
        normalize_runtime_environment(cfg)
    monkeypatch.setenv('CF_RUNTIME', cfg['chain']['runtime'])
    monkeypatch.setenv('TARGET_RL_LIBRARY', 'another-library')
    with pytest.raises(ValueError, match='TARGET_RL_LIBRARY conflicts'):
        normalize_runtime_environment(cfg)
    monkeypatch.setenv('TARGET_RL_LIBRARY', cfg['aero']['active'])
    monkeypatch.setenv('AOA_OBJECTIVE', 'unregistered-objective')
    with pytest.raises(ValueError, match='does not allow ambient'):
        normalize_runtime_environment(cfg)


def test_new_process_identity_after_real_core_initialization(cfg, tmp_path):
    marker = tmp_path/'preflight_identity.json'
    script = r'''
import sys
from pathlib import Path
from target_rl import config
from target_rl.plan_identity import content_hash, freeze_identity
from target_rl.v4r.runner import make_identity

cfg = config.load()
splits = dict(sha256='minimal-fixed-split', splits={
    'dev': [], 'train': [], 'acceptance': [], 'test': []})
resources = dict(cpu_budget=1, workers=1, test_environment='two-process-resume')
before = make_identity(cfg, splits, resources, require_clean=False)
freeze_identity(Path(sys.argv[2]), before)
if sys.argv[1] == 'first':
    from target_rl.chain import core
    core(False)
    after = make_identity(cfg, splits, resources, require_clean=False)
    assert after['id'] == before['id'], 'first core initialization changed identity'
print(before['id'])
'''
    env = dict(os.environ, TARGET_RL_CONFIG='configs/v4r_full.yaml',
               PYTHONPATH=str(config.ROOT/'src'), OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    for name in ('CF_RUNTIME', 'TARGET_RL_LIBRARY', 'AOA_OBJECTIVE',
                 'AOA_SURROGATE', 'AOA_SAFETY_VARIANT'):
        env.pop(name, None)
    outputs = []
    for phase in ('first', 'resume'):
        result = subprocess.run([sys.executable, '-c', script, phase, str(marker)],
                                cwd=config.ROOT, env=env, capture_output=True,
                                text=True, encoding='utf-8', errors='replace', timeout=240)
        assert result.returncode == 0, result.stdout + result.stderr
        outputs.append(result.stdout.strip())
    assert outputs[0] == outputs[1]
    assert marker.is_file()
