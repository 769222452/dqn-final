"""Independent, resumable multi-seed DAgger experiment for building control."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from convergence import assess
from model import Policy, train
from thermal import PARAMETERS, batch_digest, outcome_rows, rollout, scenario_batch

ROOT = Path(__file__).resolve().parent


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def write_npz(path: Path, **arrays) -> None:
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def read_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def effective_protocol(smoke: bool) -> dict:
    cfg = json.loads((ROOT / 'protocol.json').read_text(encoding='utf-8'))
    if smoke:
        cfg['scenario_counts'] = dict(train_per_seed=32, development=32, test=32)
        cfg['seeds']['training'] = cfg['seeds']['training'][:2]
        cfg['training'].update(max_generations=2, min_generations=2,
                               steps_per_generation=8, validation_every=4,
                               batch_size=32)
        cfg['statistics']['bootstrap_replicates'] = 50
    return cfg


def identity(cfg: dict) -> dict:
    files = {p.name: sha(p) for p in sorted(ROOT.glob('*.py'))}
    files['protocol.json'] = sha(ROOT / 'protocol.json')
    commit_file = ROOT / 'commit.txt'
    if commit_file.exists():
        commit = commit_file.read_text(encoding='ascii').strip()
    else:
        try:
            commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                             text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            commit = 'unavailable'
    return dict(schema='single-zone-dagger-run/1', git_commit=commit, source_sha256=files,
                effective_protocol=cfg,
                experiment_sha256=hashlib.sha256(json.dumps(dict(files=files, cfg=cfg),
                    sort_keys=True, separators=(',', ':')).encode()).hexdigest())


def save_batch(path: Path, batch: dict) -> None:
    if path.exists():
        if batch_digest(read_npz(path)) != batch_digest(batch):
            raise RuntimeError(f'dataset identity mismatch: {path}')
    else:
        write_npz(path, **batch)


def save_rows(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def flat_data(collected: list[dict], fit_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for item in collected:
        valid = item['valid'] & fit_mask[:, None]
        xs.append(item['states'][valid])
        ys.append(item['labels'][valid])
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)


def train_seed(seed: int, train_batch: dict, dev_batch: dict, cfg: dict,
               out: Path, probe: np.ndarray, experiment_id: str) -> list[dict]:
    home = out / f'seed_{seed}'
    home.mkdir(exist_ok=True)
    n = len(train_batch['case_id'])
    rng = np.random.default_rng(seed + 900000)
    perm = rng.permutation(n)
    val_count = int(n * cfg['training']['internal_validation_fraction'])
    val_mask = np.zeros(n, bool)
    val_mask[perm[:val_count]] = True
    fit_mask = ~val_mask
    write_json(home / 'split.json', dict(fit_case_ids=train_batch['case_id'][fit_mask].tolist(),
                                         validation_case_ids=train_batch['case_id'][val_mask].tolist()))
    collected = []
    rows = []
    previous = None
    scaler = None
    for generation in range(cfg['training']['max_generations']):
        prefix = home / f'generation_{generation:02d}'
        data_file = prefix.with_suffix('.npz')
        model_file = home / f'model_v{generation + 1:02d}.npz'
        meta_file = home / f'model_v{generation + 1:02d}.json'
        if meta_file.exists():
            if not data_file.exists() or not model_file.exists():
                raise RuntimeError(f'incomplete generation {generation} in {home}')
            meta = json.loads(meta_file.read_text(encoding='utf-8'))
            if meta['model_sha256'] != sha(model_file) or meta['data_sha256'] != sha(data_file):
                raise RuntimeError(f'checkpoint hash mismatch in {home}, generation {generation}')
            collected.append(read_npz(data_file))
            previous = Policy.load(model_file)
            scaler = (previous.mean, previous.scale)
            rows.append(meta['summary'])
            print(f'{seed}: generation {generation} checkpoint verified', flush=True)
            current = assess(rows, cfg['convergence'], cfg['training']['min_generations'],
                             cfg['training']['max_generations'])
            if current['status'] == 'EMPIRICALLY_STABLE':
                break
            continue
        if model_file.exists() and not meta_file.exists():
            orphan = model_file.with_name(model_file.name + '.interrupted')
            if orphan.exists():
                raise RuntimeError(f'multiple interrupted models in {home}; preserve for inspection')
            os.replace(model_file, orphan)
        start = time.monotonic()
        if data_file.exists():
            sample = read_npz(data_file)
            if sample['states'].shape[:2] != (n, cfg['steps_per_day']):
                raise RuntimeError(f'invalid interrupted data in {home}')
        else:
            actor = 'teacher' if generation == 0 else previous
            batch_data = rollout(train_batch, actor, cfg, collect=True)
            sample = {k: batch_data[k] for k in ('states', 'labels', 'valid',
                'cost', 'failures', 'comfort_rmse_c', 'mean_squared_control',
                'final_temperature_c', 'actions', 'temperatures')}
            write_npz(data_file, **sample)
        save_rows(home / f'collection_R{generation}_cases.jsonl',
                  outcome_rows(train_batch, sample))
        collected_seconds = time.monotonic() - start
        collected.append(sample)
        x, y = flat_data(collected, fit_mask)
        vx, vy = flat_data(collected, val_mask)
        if scaler is None:
            mean = x.mean(axis=0)
            scale = np.maximum(x.std(axis=0), 1e-3)
            scaler = (mean, scale)
        policy = Policy(cfg['training']['hidden'], seed + generation * 100003, *scaler)
        if previous is not None:
            policy.params = [p.copy() for p in previous.params]
        fit_start = time.monotonic()
        fit = train(policy, x, y, vx, vy, cfg['training'], seed + generation * 3079)
        fit_seconds = time.monotonic() - fit_start
        dev_start = time.monotonic()
        dev = rollout(dev_batch, policy, cfg)
        dev_rows = outcome_rows(dev_batch, dev)
        save_rows(home / f'development_v{generation + 1:02d}.jsonl', dev_rows)
        development_seconds = time.monotonic() - dev_start
        diff = 1. if previous is None else float(np.mean(np.abs(policy(probe) - previous(probe))) / 2.)
        model_hash = policy.save(model_file)
        summary = dict(seed=seed, generation=generation + 1, collection_round=f'R{generation}',
                       collection_actor='teacher' if generation == 0 else f'v{generation}',
                       collected_scenarios=n, collected_states=int(sample['valid'].sum()),
                       collection_failures=int(sample['failures'].sum()),
                       aggregated_fit_states=len(x), aggregated_validation_states=len(vx),
                       training_loss=fit['train_loss'], validation_loss=fit['validation_loss'],
                       development_cost=float(np.mean(dev['cost'])),
                       development_failures=int(dev['failures'].sum()),
                       normalized_policy_difference=diff,
                       collection_seconds=collected_seconds, training_seconds=fit_seconds,
                       development_seconds=development_seconds,
                       generation_wall_seconds=time.monotonic() - start,
                       model_sha256=model_hash, data_sha256=sha(data_file))
        summary['development_change_from_previous'] = (
            summary['development_cost'] - rows[-1]['development_cost'] if rows else 0.)
        summary['historical_best_development_cost'] = min(
            [summary['development_cost']] + [r['development_cost'] for r in rows])
        version_payload = dict(experiment_id=experiment_id, seed=seed, generation=generation + 1,
            parent_model_sha256=rows[-1]['model_sha256'] if rows else None,
            cumulative_data_sha256=[r['data_sha256'] for r in rows] + [summary['data_sha256']],
            model_sha256=model_hash)
        summary['version_identity_sha256'] = hashlib.sha256(json.dumps(
            version_payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        write_json(meta_file, dict(summary=summary, model_sha256=model_hash,
                                   data_sha256=summary['data_sha256'], checkpoints=fit['checkpoints'],
                                   optimizer_steps=fit['optimizer_steps'], version=version_payload))
        rows.append(summary)
        previous = policy
        report = assess(rows, cfg['convergence'], cfg['training']['min_generations'],
                        cfg['training']['max_generations'])
        write_json(home / 'convergence.json', report)
        print(f"{seed}: v{generation + 1} dev={summary['development_cost']:.5f} "
              f"val={summary['validation_loss']:.5f} {report['status']}", flush=True)
        if report['status'] == 'EMPIRICALLY_STABLE':
            break
    return rows


def bootstrap_difference(a: np.ndarray, b: np.ndarray, repeats: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    delta = np.asarray(a) - np.asarray(b)
    samples = np.empty(repeats)
    for i in range(repeats):
        samples[i] = delta[rng.integers(len(delta), size=len(delta))].mean()
    return dict(mean=float(delta.mean()), ci95=[float(q) for q in np.quantile(samples, [.025, .975])])


def bootstrap_mean(values: np.ndarray, repeats: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    means = np.empty(repeats)
    for i in range(repeats):
        means[i] = values[rng.integers(len(values), size=len(values))].mean()
    return [float(q) for q in np.quantile(means, [.025, .975])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--seed-workers', type=int)
    args = parser.parse_args()
    cfg = effective_protocol(args.smoke)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = identity(cfg)
    manifest_file = out / 'identity.json'
    if manifest_file.exists():
        existing = json.loads(manifest_file.read_text(encoding='utf-8'))
        if existing['experiment_sha256'] != manifest['experiment_sha256']:
            raise RuntimeError('run identity changed; refusing to reuse output')
    else:
        if list(out.iterdir()):
            raise RuntimeError('output directory is nonempty without identity')
        write_json(manifest_file, manifest)
    counts = cfg['scenario_counts']
    dev = scenario_batch(counts['development'], cfg['seeds']['development'], cfg['ranges'], 'dev')
    test = scenario_batch(counts['test'], cfg['seeds']['test'], cfg['ranges'], 'test')
    save_batch(out / 'development_scenarios.npz', dev)
    save_batch(out / 'test_scenarios_sealed.npz', test)
    trains = {}
    for seed in cfg['seeds']['training']:
        batch = scenario_batch(counts['train_per_seed'], seed, cfg['ranges'], f'train{seed}')
        trains[seed] = batch
        save_batch(out / f'training_scenarios_seed{seed}.npz', batch)
    digests = dict(development=batch_digest(dev), test=batch_digest(test),
                   training={str(s): batch_digest(b) for s, b in trains.items()})
    write_json(out / 'dataset_identity.json', digests)
    probe = rollout(dev, 'baseline', cfg, collect=True)['states'].reshape(-1, 12)
    all_rows = []
    seed_workers = args.seed_workers or min(5, len(trains))
    if seed_workers < 1 or seed_workers > len(trains):
        raise ValueError('seed-workers outside available training seed count')
    if seed_workers == 1:
        for seed, batch in trains.items():
            all_rows.extend(train_seed(seed, batch, dev, cfg, out, probe,
                                       manifest['experiment_sha256']))
    else:
        with ProcessPoolExecutor(max_workers=seed_workers) as pool:
            futures = [pool.submit(train_seed, seed, batch, dev, cfg, out, probe,
                                   manifest['experiment_sha256'])
                       for seed, batch in trains.items()]
            for future in futures:
                all_rows.extend(future.result())
    with (out / 'generation_history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    per_seed = {}
    for seed in trains:
        candidates = [r for r in all_rows if r['seed'] == seed]
        best = min(candidates, key=lambda r: (r['development_cost'], r['generation']))
        convergence = assess(candidates, cfg['convergence'], cfg['training']['min_generations'],
                             cfg['training']['max_generations'])
        per_seed[str(seed)] = dict(best_generation=best['generation'],
                                  best_development_cost=best['development_cost'],
                                  generations_run=len(candidates), stop=convergence['status'])
    global_best = min(all_rows, key=lambda r: (r['development_cost'], r['seed'], r['generation']))
    selection = dict(rule='minimum frozen development cost; ties: seed then generation',
                     selected_seed=global_best['seed'], selected_generation=global_best['generation'],
                     selected_development_cost=global_best['development_cost'],
                     selected_model_sha256=global_best['model_sha256'], per_seed=per_seed,
                     test_opened_after_selection=True)
    write_json(out / 'model_selection.json', selection)
    write_json(out / 'convergence_report.json',
               dict(per_seed=per_seed, empirical_only=True, strict_mathematical_convergence=False,
                    any_empirically_stable=any(v['stop'] == 'EMPIRICALLY_STABLE'
                                            for v in per_seed.values())))
    report_file = out / 'final_test_report.json'
    if report_file.exists():
        report = json.loads(report_file.read_text(encoding='utf-8'))
        if report['selected_model_sha256'] != selection['selected_model_sha256']:
            raise RuntimeError('existing final test belongs to another selected model')
    else:
        baseline = rollout(test, 'baseline', cfg)
        baseline_rows = outcome_rows(test, baseline)
        save_rows(out / 'final_test_baseline_cases.jsonl', baseline_rows)
        seed_results = {}
        for seed_text, info in per_seed.items():
            model_path = out / f"seed_{seed_text}" / f"model_v{info['best_generation']:02d}.npz"
            policy = Policy.load(model_path)
            tested = rollout(test, policy, cfg)
            rows = outcome_rows(test, tested)
            save_rows(out / f'final_test_seed{seed_text}_cases.jsonl', rows)
            cost = tested['cost']
            seed_results[seed_text] = dict(generation=info['best_generation'],
                mean_cost=float(cost.mean()), cost_std_across_scenarios=float(cost.std(ddof=1)),
                mean_cost_ci95=bootstrap_mean(cost, cfg['statistics']['bootstrap_replicates'],
                    cfg['statistics']['bootstrap_seed'] + int(seed_text) + 100000),
                numerical_failures=int(tested['failures'].sum()), denominator=len(cost),
                baseline_minus_student=bootstrap_difference(baseline['cost'], cost,
                    cfg['statistics']['bootstrap_replicates'],
                    cfg['statistics']['bootstrap_seed'] + int(seed_text)))
        selected_seed = str(selection['selected_seed'])
        selected_rows = [json.loads(line) for line in
            (out / f'final_test_seed{selected_seed}_cases.jsonl').read_text(encoding='utf-8').splitlines()]
        strata = []
        for cell in range(16):
            selected = [r['cost'] for r in selected_rows if r['stratum'] == cell]
            control = [r['cost'] for r in baseline_rows if r['stratum'] == cell]
            strata.append(dict(stratum=cell, n=len(selected), student_mean_cost=float(np.mean(selected)),
                               baseline_mean_cost=float(np.mean(control)),
                               student_failures=sum(r['status'] != 'COMPLETED' for r in selected_rows
                                                    if r['stratum'] == cell)))
        report = dict(selected_model_sha256=selection['selected_model_sha256'],
            selected_seed=selection['selected_seed'], selected_generation=selection['selected_generation'],
            test_dataset_sha256=digests['test'], test_denominator=len(test['case_id']),
            baseline_mean_cost=float(baseline['cost'].mean()),
            baseline_mean_cost_ci95=bootstrap_mean(baseline['cost'],
                cfg['statistics']['bootstrap_replicates'], cfg['statistics']['bootstrap_seed']),
            baseline_numerical_failures=int(baseline['failures'].sum()),
            selected_student=seed_results[selected_seed], all_seed_models=seed_results,
            training_seed_mean_test_cost=float(np.mean([x['mean_cost'] for x in seed_results.values()])),
            training_seed_std_test_cost=float(np.std([x['mean_cost'] for x in seed_results.values()], ddof=1)),
            strata=strata, test_used_for_training_or_selection=False,
            confidence_interval_method='paired complete-scenario bootstrap, 95%')
        write_json(report_file, report)
    from plots import create_figures
    create_figures(out, cfg, trains, dev, test, all_rows, report)
    from report import create_report
    create_report(out, cfg, all_rows, per_seed, selection, report)
    print(json.dumps(dict(result='complete', output=str(out), selection=selection,
                          selected_test=report['selected_student']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
