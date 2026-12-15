"""Offline intervention checks. These are separate arms, never a best-of-case selector."""
from __future__ import annotations

import argparse
import gzip
import time
from pathlib import Path

import numpy as np
from target_rl import config
from target_rl.chain import core
from target_rl.plan_evidence import RecordedChainFlight, flight_result
from target_rl.plan_identity import content_hash, dependency_manifest, file_sha256, runtime_versions
from target_rl.scenario import Scenario, Target
from target_rl.v4r import paired_evidence as ev, policy_control as pc
from .audit import canonical, check, read, sha

# Only development data may be replayed by the smoke CLI.
DEV = '01221134d038c4a058ad5b1799e18edf57f3bbc35c90b4fadbf14de3302016fe'
CHECKPOINTS = {
    'fixed17': 'd4c20a743a1232c973051f46177f49aed84204ab680bfaa4f8ffd7673cf90604',
    'morph17': 'b4cb2e33818783bd23719c0f43cad6325bfb79c3bed03c96bbe38becf9d15c4a',
    'morph41': 'd93f8efaca73407d32ed24ac7894898e01bdb12eee006bcd31d7b4c3b1ebfcc5',
}
# These modes apply to the entire episode. There is no access to a paired outcome.
MODES = ('locked','zero_request','free')
LOCK = 'F8D_01351'


def arm_permissions(model, mode):
    check(mode in MODES, 'unknown intervention')
    lock = model['fit_identity'].get('geometry_lock')
    if lock is not None:
        check(lock == LOCK and mode == 'locked', 'fixed policy cannot run unlocked')
    return mode != 'locked'


class Intervention(pc.PolicyController):
    """The active geometry permission is fixed before reset, never inferred from w."""
    def __init__(self, env, policy, mode):
        check(env.morph == arm_permissions(policy, mode), 'permission mismatch')
        super().__init__(env, policy)
        self.mode = mode
        self.decision_log = []
        self.plans = []

    def plan(self, env):
        raw = super().plan(env)
        retained = raw.copy()
        if self.mode != 'free':
            retained[3:] = 0.
        self.plans.append(dict(t=env.t, bounded=raw.tolist(), retained=retained.tolist()))
        return retained


class Observed(RecordedChainFlight):
    def __init__(self, case, morph):
        super().__init__(Scenario(**case['scenario']), Target(**case['target']), morph=morph)
        self.execution_log = []
        self.states = []
        sim = core(False)['env']
        check(sim.db.ids[sim.start] == LOCK and len(set(sim.db.candidates)) == 2091 and
              sim.oracle_enabled and sim.lookahead_guard is None, 'runtime drift')
        check(self.w['drag'].morph == morph, 'wrong predictor permissions')

    def _chain_step(self, level):
        super()._chain_step(level)
        sim = core(False)['env']
        step = self.execution_log[-1]
        check(sim.db.fixed == (None if self.morph else sim.start), 'physical mode drift')
        if not self.morph:
            check(step['source'] == step['target'] == sim.start and
                  self.n_switches == self.w_cur == 0, 'geometry lock violated')
        check(self.chain_state['transition'].duration == 8., 'transition duration')
        self.states.append(list(self.x))


def validate_log(out):
    row, actions, steps = out['row'], out['requests'], out['execution']
    st = row['evidence_stats']
    check(len(steps) == st['attempted_steps'] == len(out['states']) and
          len(actions) == (len(steps)+3)//4 and len(out['plans']) == (len(steps)+15)//16,
          'missing decision or step')
    check(sum(x['committed'] for x in steps) == st['committed_steps'], 'committed count')
    table = out['certified_cl_values']
    for i, e in enumerate(steps):
        request = actions[i//4]
        check(request['t'] == 12*(i//4) and request['morph'] == (out['mode'] != 'locked') and
              request['cycle'] == i//16+1 and request['retained'] == out['plans'][i//16]['retained']
              and request['requested_w'] == e['requested_w'] and e['t'] == 3*i, 'misaligned action')
        if e['committed']:
            check(e['end'] == e['t']+3 and type(e['certified_index']) is int
                  and 0 <= e['certified_index'] < len(table)
                  and np.isfinite(e['certified_cl']) and table[e['certified_index']] == e['certified_cl']
                  and e['channel'], 'commit receipt')
        else:
            check(i == len(steps)-1 and e['end'] == e['t'] and e['certified_index'] is None
                  and e['certified_cl'] is None and e['channel'] is None, 'spurious execution')
        if out['mode'] != 'free':
            check(e['requested_w'] == 0 and not any(request['retained'][3:]), 'nonzero projection')
        if out['mode'] == 'locked':
            check(e['source'] == e['target'] == out['start'] and e['switches'] == 0, 'lock')


def evaluate(case, policy, mode, cfg):
    morph = arm_permissions(policy, mode)
    begin = time.perf_counter()
    env = Observed(case, morph)
    ctrl = Intervention(env, policy, mode)
    while not env.done:
        env.step(ctrl.action(env))
    row = flight_result(env, time.perf_counter()-begin)
    row.update(case_id=case['case_id'], scenario_id=case['scenario_id'],
               stratum=case['case_id'].rsplit('_',1)[-1],
               controller=dict(kind='paired_control', policy_sha256=ctrl.policy['sha256'],
                               inference_wall_s=ctrl.inference_wall_s, cycles=ctrl.cycles,
                               certifier_q_margin=ctrl.q_margin, mode=mode))
    ev.check_row(row, case, cfg, *ev.validate_paired_config(cfg))
    out = dict(case=case, row=row, mode=mode, start=int(core(False)['env'].start),
               certified_cl_values=[float(x) for x in core(False)['env'].cl_actions],
               plans=ctrl.plans, requests=ctrl.decision_log, execution=env.execution_log, states=env.states)
    validate_log(out)
    return out


def setup(args):
    cfg = config.load()
    check(content_hash(cfg) == '11002db389fe4dcf5264422d9b05ea0d5a6ade82ff22c6dafe88760b80d8d4f7',
          'use the original configs/v4r_decision_restart_s23.yaml')
    physics = dependency_manifest(cfg, config.ROOT, active_only=True)
    check(physics['sha256'] == '89781e2350194faf76cbb74b285810670ea02bc086ae3c0eec331590761e18a9',
          'physical dependencies changed')
    models = {}
    for name, fp in [('fixed17', args.fixed), ('morph17', args.morph), ('morph41', args.reference)]:
        data = read(fp)
        if name == 'fixed17':
            check(data['schema'] == 'v4r-fixed-dagger/1' and data['geometry'] == LOCK, 'fixed envelope')
            data = data['inner']
        policy = pc.verify_policy(data, cfg=cfg)
        check(policy['sha256'] == CHECKPOINTS[name], 'checkpoint identity')
        models[name] = policy
    check(models['fixed17']['holdout_scenarios'] == models['morph17']['holdout_scenarios'], 'split drift')
    return cfg, models, physics


def compare_original(record, path):
    # Used only after flying, never while choosing an action or selecting an arm.
    matches = [x for x in map(ev.strict_json, path.read_text(encoding='utf8').splitlines())
               if x['case_id'] == record['case']['case_id']]
    check(len(matches) == 1, 'historical case absent or repeated')
    old, row = matches[0], record['row']
    check(old['controller']['policy_sha256'] == row['controller']['policy_sha256'] and
          old['scenario_id'] == row['scenario_id'], 'wrong reference checkpoint or case')
    for key in ('hit','n_switches','t_end','reason','channels','failure_category','target_range_km','target_speed_mps'):
        check(row[key] == old[key], 'historical replay drift: '+key)
    for key in ('G','range_km','V_end','h_end','min_margin'):
        check(np.isclose(row[key], old[key], rtol=1e-10, atol=1e-9), 'endpoint drift: '+key)
    return {k: row[k]-old[k] for k in ('range_km','V_end','h_end','min_margin','G')}


def main():
    ap = argparse.ArgumentParser(description='One development case across five predeclared checks')
    for n in ('dev','fixed','morph','reference','fixed_rows','morph_rows','reference_rows','out'):
        ap.add_argument('--'+n, type=Path, required=True)
    ap.add_argument('--case', default='ld_90000_M')
    args = ap.parse_args()
    cases = read(args.dev)
    check(content_hash(cases) == DEV, 'development manifest changed')
    case, = [c for c in cases if c['case_id'] == args.case]
    cfg, models, physics = setup(args)
    arms = [('fixed17','locked',args.fixed_rows), ('morph17','free',args.morph_rows),
            ('morph41','free',args.reference_rows), ('morph17','locked',None), ('morph17','zero_request',None)]
    args.out.mkdir(parents=True, exist_ok=False)
    files = [p for prefix in ('src/target_rl','src/certified_flight','experiments/v4r/paired_review_20261215')
             for p in (config.ROOT/prefix).rglob('*.py')]
    binding = dict(cfg=content_hash(cfg), physics=physics['sha256'], actors=CHECKPOINTS, dev=DEV,
                   case=content_hash(case), code={p.relative_to(config.ROOT).as_posix():file_sha256(p) for p in files},
                   runtime=runtime_versions(), arms=[(n,m) for n,m,_ in arms])
    (args.out/'identity.json').write_bytes(canonical(binding))
    report = {}
    for name, mode, ref in arms:
        result = evaluate(case, models[name], mode, cfg)
        label = name+'_'+mode
        target = args.out/(label+'.json.gz')
        target.write_bytes(gzip.compress(canonical(dict(identity=sha(canonical(binding)),data=result)), mtime=0))
        replay = None if ref is None else compare_original(result, ref)
        report[label] = dict(replay=replay, trace=file_sha256(target), switches=result['row']['n_switches'],
                             requests=len(result['requests']), steps=len(result['execution']))
        print(label, report[label], flush=True)
    (args.out/'checked.json').write_bytes(canonical(report))


if __name__ == '__main__':
    main()
