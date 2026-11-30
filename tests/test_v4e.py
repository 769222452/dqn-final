"""v4e: fixes of the second external diagnosis.
1 phase-mixed decision times; 2 prediction validity and age; 3 full alternatives with distinct executed CL;
4 closed-loop continuation with a held w level."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
CFG = 'configs/v4e.yaml'


def run(code, timeout=1200):
    env = dict(os.environ, TARGET_RL_CONFIG=CFG, TARGET_RL_LIBRARY='F8D2000B', CF_RUNTIME='configs/runtime_v4c.json',
               PYTHONPATH=str(ROOT/'src'))
    r = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0 and 'ok' in r.stdout, r.stderr[-3000:]


def test_phase_mixed_times_cover_all_prediction_ages_in_every_visit():
    from target_rl import train as T
    covered = set()
    for visit in range(8):
        ts = T.state_times(visit, 13, 96., 12., 1200., mix=True, late=2, key=5)
        assert {round(t) % 48 for t in ts} == {0, 12, 24, 36}, ts
        assert sum(t >= 1008 for t in ts) >= 3
        covered |= set(ts)
    assert set(np.arange(0., 1200., 12.)) <= covered
    # default unchanged (v4d)
    assert T.state_times(0, 13, 96., 12., 1200.) == [96.*j for j in range(13)]


def test_closed_loop_continuation_holds_the_w_level():
    run('''
from target_rl import config, flight as F, train as T

class Env:          # minimal flight: records the actions it receives
    morph = True
    def __init__(self):
        self.t, self.done, self.cl_t, self.seen = 0., False, .05, []
    def features(self, extra=True):
        return [0.]*19
    def step(self, a):
        self.seen.append((self.t, a))
        self.t += 12.
        self.done = self.t >= 120.
        return self

chain = [dict(kind='constant', action=F.encode(2, 0))]
e = T.fly(Env(), chain, override=(24., F.encode(3, 4), 4), mode='closed')
got = {t: F.decode(a) for t, a in e.seen}
assert got[24.] == (3, 4)
assert all(got[t] == (2, 4) for t in (36., 48., 60.)), got      # w held 48 s, CL from the policy
assert got[72.] == (2, 0) and got[0.] == (2, 0)
assert T.cf_mode() == 'closed'
print('ok')
''')


def test_prediction_validity_age_and_distinct_cl_alternatives():
    run('''
import numpy as np
from target_rl import flight as F
from target_rl.chain import ChainFlight
from target_rl.policy import NAMES, alternatives, distinct_cl
from target_rl.scenario import scenario, Target
e = ChainFlight(scenario('L2', 1100), Target('x', 2100., 1400.), True)
f = e.features(extra=True)
assert len(f) == len(NAMES) and f[NAMES.index('pred_valid')] == 1. and f[NAMES.index('pred_age')] == 0.
e.step(F.encode(2, 0))
assert abs(e.features(extra=True)[NAMES.index('pred_age')]-.25) < 1e-9
# a prediction from a slow state stops below the Mach support before 1200 s: flagged, range extrapolated
p = e.fork()
p.x[1] = 1150.
p._predict()
assert not p.pred_valid and p.pred_t_end < 1200.
assert p.features(extra=True)[NAMES.index('pred_valid')] == 0.
a0 = F.encode(2, 0)
full = alternatives(a0, 12., 0, True)
assert len(full) == 4+5
kept = distinct_cl(e, a0, full, True)
assert all(a in kept for a in full if F.decode(a)[0] == 2)                     # every w level
cls = [e.preferred_chain_cl(e.cl_t+F.world(True)['cl_levels'][F.decode(a)[0]]) for a in kept if F.decode(a)[0] != 2]
base = e.preferred_chain_cl(e.cl_t)
assert len(set(cls)) == len(cls) and base not in cls
print('ok', len(kept))
''')
