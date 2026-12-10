import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parents[1] / 'experiments/v4r/full_dagger_convergence_20261210'
spec = importlib.util.spec_from_file_location('full_dagger_convergence', HERE/'convergence.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
CFG = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))['convergence']


def rows(hits, errors=None, differences=None):
    errors = errors or [.1]*len(hits)
    differences = differences or [.01]*len(hits)
    return [dict(development_hit_rate=h, internal_validation_error=e,
                 normalized_policy_difference=d)
            for h, e, d in zip(hits, errors, differences)]


def state(data, maximum=30):
    return mod.assess(data, CFG, 8, maximum)['status']


def test_sustained_improvement_is_not_stable():
    assert state(rows([.2 + .02*i for i in range(12)])) == 'UNSTABLE'


def test_oscillation_is_not_stable():
    assert state(rows([.5 if i % 2 else .7 for i in range(12)],
                      differences=[.08]*12)) == 'UNSTABLE'


def test_saturation_requires_eight_generations():
    assert state(rows([.6]*7)) == 'INSUFFICIENT_EVIDENCE'
    assert state(rows([.6]*8)) == 'EMPIRICALLY_STABLE'


def test_sustained_validation_deterioration_is_not_stable():
    assert state(rows([.6]*12, [.1 + .01*i for i in range(12)])) == 'UNSTABLE'


def test_maximum_is_reported_without_claiming_convergence():
    assert state(rows([.2 + .01*i for i in range(30)]), 30) == 'MAX_GENERATIONS_REACHED'
