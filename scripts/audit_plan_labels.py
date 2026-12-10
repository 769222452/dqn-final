"""Describe existing DAgger labels and their recorded training split without fitting or flying."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from target_rl import config
from target_rl.plan_identity import file_sha256
from target_rl.v4r.paired_evidence import strict_json
from target_rl.v4r.paired_identity import check_label_identity, check_policy_contract, verify_collection_index


def read(path):
    return strict_json(path.read_text(encoding='utf-8'))


def pool_component_metrics(groups):
    corrections = sum(n for n, sums in groups if sums.shape[1] > 0)
    components = sum(n * sums.shape[1] for n, sums in groups)
    if not components:
        return dict(corrections=0, components=0, clipped_components=0, clipped_fraction=None,
                    original_plan_rmse=None, clipped_delta_rmse=None)
    sums = sum(values.sum(axis=1) for _, values in groups)
    return dict(corrections=corrections, components=components, clipped_components=int(sums[0]),
                clipped_fraction=float(sums[0]/components),
                original_plan_rmse=float(np.sqrt(sums[2]/components)),
                clipped_delta_rmse=float(np.sqrt(sums[3]/components)))


def audit(policy_path, folders):
    from target_rl.v4r.policy_control import forward, squash, verify_policy
    model = verify_policy(read(policy_path))
    check_policy_contract(model, config.load('configs/v4r_decision_restart_s23.yaml'))
    fit = set(model['fit_cases'])
    holdout = set(model['holdout_scenarios'])
    source_hashes = [x['index_sha256'] for x in model['fit_identity']['plan_data']]
    if len(folders) != len(source_hashes):
        raise ValueError("supply the complete set of input rounds used by this policy, in order")
    report = dict(policy_file_sha256=file_sha256(policy_path), rounds=[], teacher_previous_plan='NOT_RECORDED')
    seen = set()
    included = set()
    shift, scale = np.array(model['obs_mean']), np.array(model['obs_std'])
    lo, hi = np.asarray(model['bounds'])
    limit = np.array(model['delta'])
    weights = [np.array(w) for w in model['correction_head']]
    component_phases = np.tile(np.arange(3), 2)  # [r1, r2, r3, w1, w2, w3]
    total_plans = 0
    for folder, expected_hash in zip(folders, source_hashes):
        index_path = folder/'index.json'
        if file_sha256(index_path) != expected_hash:
            raise ValueError(f"round index digest mismatch: {index_path}")
        index = read(index_path)
        verify_collection_index(index, folder, 'collect')
        check_label_identity(index['planner'], model['drag_model'], model['certifier_q_margin'])
        seeds = index['seeds']
        expected = {f'ld_{seed}_{s}' for seed in range(seeds[0], seeds[1]+1) for s in 'FM'}
        counts = Counter()
        groups = {}
        skipped = []
        round_ids = set()
        for entry in index['flights']:
            cid = entry['case']
            if cid not in expected or cid in seen:
                raise ValueError(f"unexpected or duplicate case {cid}")
            seen.add(cid)
            round_ids.add(cid)
            path = folder/(cid+'.npz')
            if file_sha256(path) != entry['sha256']:
                raise ValueError(f"plan file digest mismatch: {cid}")
            with np.load(path, allow_pickle=False) as z:
                x, y = z['obs'], z['plans']
            n = entry['n_plans']
            if type(n) is not int or n < 0 or len(x) != n or len(y) != n:
                raise ValueError(f"label count mismatch: {cid}")
            # The collector serializes empty lists as shape (0,) on a zero-cycle failure.
            if n == 0:
                if x.shape not in ((0,), (0, 30)) or y.shape not in ((0,), (0, 6)):
                    raise ValueError(f"invalid empty sample: {cid}")
            elif (x.shape != (n, 30) or y.shape != (n, 6) or x.dtype.kind not in 'ifu'
                  or y.dtype.kind not in 'ifu' or not np.isfinite(x).all() or not np.isfinite(y).all()):
                raise ValueError(f"invalid sample: {cid}")
            if n < 2:
                skipped.append(dict(case=cid, n_plans=n, reason='fewer_than_two_cycles'))
                continue
            included.add(cid)
            total_plans += n
            split = 'internal_validation' if cid.rsplit('_', 1)[0] in holdout else 'train'
            counts[split+'_first_cycle'] += 1
            counts[split+'_corrections'] += n-1
            prev = x[1:, -6:]
            raw = y[1:]-prev
            used = np.clip(raw, -limit, limit)
            # Stored input only. No environment/teacher calls and no inferred teacher state.
            predicted_delta = squash(forward(weights, (x[1:]-shift)/scale)[0], -limit, limit)
            predicted_plan = np.clip(prev+predicted_delta, lo, hi)
            phases = x[1:, 19:22]
            if not (np.isin(phases, [0, 1]).all() and (phases.sum(axis=1) == 1).all()):
                raise ValueError(f"invalid recorded phase feature: {cid}")
            for phase in range(3):
                mask = phases[:, phase] == 1
                if not mask.any():
                    continue
                group = groups.setdefault((split, phase), dict(n=0, sums=np.zeros((4, 6))))
                group['n'] += int(mask.sum())
                group['sums'] += np.stack([(raw[mask] != used[mask]).sum(axis=0),
                                          np.abs(raw[mask]-used[mask]).sum(axis=0),
                                          np.square(predicted_plan[mask]-y[1:][mask]).sum(axis=0),
                                          np.square(predicted_delta[mask]-used[mask]).sum(axis=0)])
        if round_ids != expected:
            raise ValueError(f"missing cases: {sorted(expected-round_ids)}")
        metrics = {}
        pooled = {}
        by_phase_status = {}
        for (split, phase), group in groups.items():
            frac, amount, original, clipped = group['sums']/group['n']
            metrics[f'{split}/phase_{phase+1}'] = dict(
                corrections=group['n'], clipped_fraction=frac.tolist(),
                mean_abs_clipped_amount=amount.tolist(), original_plan_rmse=np.sqrt(original).tolist(),
                clipped_delta_rmse=np.sqrt(clipped).tolist())
        for split in ('train', 'internal_validation'):
            members = [(phase, g['n'], g['sums']) for (side, phase), g in groups.items() if side == split]
            if members:
                pooled[split] = pool_component_metrics([(n, sums) for _, n, sums in members])
                by_phase_status[split] = dict(
                    active=pool_component_metrics([(n, sums[:, component_phases >= phase])
                                                   for phase, n, sums in members]),
                    expired=pool_component_metrics([(n, sums[:, component_phases < phase])
                                                    for phase, n, sums in members]))
        report['rounds'].append(dict(index_sha256=expected_hash, seed_range=seeds, counts=dict(counts),
                                     short_flights=skipped, correction_dimensions_by_phase=metrics,
                                     pooled_by_split=pooled, components_by_phase_status=by_phase_status))
    if included != fit or len(included) != model['n_flights'] or total_plans != model['n_plans']:
        raise ValueError("sample set does not match policy fit")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', required=True, type=Path)
    p.add_argument('--round', dest='folders', action='append', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error('output exists')
    try:
        result = dict(status='VALID', **audit(args.policy, args.folders))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        result = dict(status='NOT_VERIFIED', error=str(exc))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return int(result['status'] != 'VALID')


if __name__ == '__main__':
    raise SystemExit(main())
