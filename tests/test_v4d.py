"""v4d: the fixes of the certified-v4 audit.
1 fixed geometry really locked; 2 evaluation identity; 3 truth density inside every step; 4 12 s pulse counterfactuals;
5 per-case decision-time offsets covering every decision time."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def run(code, cfg='configs/v4d.yaml', timeout=1200):
    env = dict(os.environ, TARGET_RL_CONFIG=cfg, TARGET_RL_LIBRARY='F8D2000B', CF_RUNTIME='configs/runtime_v4c.json',
               PYTHONPATH=str(ROOT/'src'))
    r = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0 and 'ok' in r.stdout, r.stderr[-3000:]


def test_fixed_geometry_is_locked_on_the_deployed_chain():
    run('''
from target_rl import flight as F
from target_rl.chain import ChainFlight, core
from target_rl.scenario import scenario, Target
e = ChainFlight(scenario('L2', 1100), Target('x', 2100., 1400.), False)      # surrogate + look-ahead, fixed geometry
start = core()['env'].start
for a in (F.encode(2, 0, False), F.encode(4, 0, False), F.encode(0, 0, False), F.encode(2, 0, False)):
    e.step(a)
    z = e.chain_state['transition']
    assert z.source == start and z.target == start, (z.source, z.target)
assert e.n_switches == 0 and not e.failed and e.t == 48.
m = ChainFlight(scenario('L2', 1100), Target('x', 2100., 1400.), True)        # morphing at w = 0 still picks shapes
for _ in range(4):
    m.step(F.encode(2, 0, True))
print('ok', m.n_switches)
''')


def test_truth_density_follows_the_field_inside_each_step():
    from certified_flight.aero import AeroDatabase
    from certified_flight.mission import Mission
    from certified_flight.plant import CompiledPlant
    from certified_flight.truth import TruthPlant
    m = Mission(ROOT, 'configs/mission.yaml')
    db = AeroDatabase(ROOT/'data'/'geometry_f8d2000b')
    tp = TruthPlant(CompiledPlant(m, db), 'F8D_01351')
    x = np.array(m.data['initial_state']['x_h_V_gamma_s'], float)
    k = db.index['F8D_01351']

    class Sc:
        k_lift, k_drag = 1., 1.
    s0 = x[3]
    tp.set_scenario(lambda s: 1.+2e-6*(s-s0), Sc(), None)          # density ratio rising 0.2 % per km
    coarse = tp.integrate(x, np.full(6, .06), np.arange(7)*.5, k, k, 1., 0., .5)
    fine = tp.integrate(x, np.full(6, .06), np.arange(7)*.5, k, k, 1., 0., .1)
    assert np.allclose(coarse['x'][-1], fine['x'][-1], rtol=0, atol=[.05, 1e-3, 1e-6, .05])
    # q at every RK stage uses the field at that stage's own position
    smp = coarse['samples']
    q_nominal = tp.nominal.integrate(x, np.full(6, .06), np.arange(7)*.5, k, k, 1., 0., .5)['samples'][4]
    ratio = smp[4]/q_nominal
    assert ratio.max() > 1.01 and np.allclose(ratio, 1.+2e-6*(smp[3]-s0), atol=2e-3)
    frozen = TruthPlant(tp.nominal, 'F8D_01351')
    frozen.set_scenario(lambda s: 1.+2e-6*(s-s0) if s <= s0 else 1., Sc(), None)
    assert not np.allclose(frozen.integrate(x, np.full(6, .06), np.arange(7)*.5, k, k, 1., 0., .5)['x'][-1], coarse['x'][-1])


def test_pulse_counterfactual_restores_the_recorded_cl_target():
    run('''
import yaml, tempfile
from target_rl import config, flight as F, train as T
from target_rl.chain import ChainFlight
from target_rl.scenario import scenario, Target
assert T.pulse_mode()
rule = [dict(kind='pfb', morph=True, **config.load()['start_rule'])]
sc, tg = scenario('L2', 1100), Target('x', 2100., 1400.)
log = []
base = T.fly(ChainFlight(sc, tg, True, physics_controller=True), rule, log=log, until=60.)
sched = T.schedule_dict(log)
assert all(isinstance(v, tuple) for v in sched.values())
up = F.encode(4, 0, True)                       # +0.005 at t = 12 s instead of the recorded action
b = T.fly(ChainFlight(sc, tg, True, physics_controller=True), rule, override=(12., up), schedule=sched, until=36.)
assert abs(sched[24][1]-log[2][2]) < 1e-12
# after the pulse, the CL target follows the record again: the value before the action at 36 s is the recorded one
assert abs(b.cl_t-sched[36][1]) < 1e-12, (b.cl_t, sched[36][1])
print('ok')
''')


def test_identity_changes_with_the_setting():
    from target_rl.util import identity_hash
    a = identity_hash({'start_rule': {'v_brake': 25}}, [{'target': {'range_km': 2000.}}])
    b = identity_hash({'start_rule': {'v_brake': 80}}, [{'target': {'range_km': 2000.}}])
    c = identity_hash({'start_rule': {'v_brake': 25}}, [{'target': {'range_km': 2500.}}])
    assert len({a, b, c}) == 3


def test_per_case_offsets_cover_every_decision_time():
    from target_rl import train as T
    covered = set()
    for visit in range(8):
        covered |= set(T.state_times(visit, 13, 96., 12., 1200.))
    assert covered == set(np.arange(0., 1200., 12.))
