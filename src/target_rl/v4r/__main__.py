"""One entry point for V4R inspection and resumable Linux execution."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def _arguments():
    parser = argparse.ArgumentParser(prog='python -m target_rl.v4r')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('doctor', 'run', 'status'):
        sub = commands.add_parser(name)
        sub.add_argument('--config', default='configs/v4r_full.yaml')
        sub.add_argument('--out', default='runs/v4r_full')
        if name != 'status':
            sub.add_argument('--cpu-budget', type=int, default=64)
            sub.add_argument('--workers', default='auto')
        if name == 'run':
            sub.add_argument('--resume', action='store_true',
                             help='Check and reuse only identity-complete existing jobs (the default behavior).')
            sub.add_argument('--through', default='report',
                             choices=('engineering', 'benchmark', 'probe', 'pilot',
                                      'train', 'evaluate', 'report'))
            sub.add_argument('--max-wall-hours', type=float)
            sub.add_argument('--max-core-hours', type=float)
            sub.add_argument('--max-disk-gb', type=float)
    return parser.parse_args()


def main():
    args = _arguments()
    # This must precede imports of NumPy, CasADi and the certified chain.
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['TARGET_RL_CONFIG'] = args.config
    from target_rl import config
    from .runner import STAGES, doctor, run
    from .identity import normalize_runtime_environment
    cfg = config.load()
    normalize_runtime_environment(cfg)
    out = Path(args.out).resolve()
    if args.command == 'status':
        stages = {}
        for name in STAGES:
            path = out/'stages'/f'{name}.json'
            stages[name] = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None
        print(json.dumps(dict(output=str(out), stages=stages), ensure_ascii=False, indent=2))
        return
    if args.cpu_budget < 1:
        raise ValueError('--cpu-budget must be positive')
    if args.command == 'doctor':
        from target_rl.plan_identity import _write_once
        report = doctor(cfg, out, args.cpu_budget, args.workers)
        path = out/'doctor'/f'{report["provisional_identity"]}.json'
        _write_once(path, report)
        print(json.dumps(dict(path=str(path), provisional_identity=report['provisional_identity'],
                              action_counts=report['action_counts'],
                              workload=report['workload'],
                              resource_limits=report['resource_limits'],
                              codegen=report['codegen']), ensure_ascii=False, indent=2))
        return
    result = run(out, cfg, cpu_budget=args.cpu_budget, workers=args.workers,
                 through=args.through, max_wall_hours=args.max_wall_hours,
                 max_core_hours=args.max_core_hours, max_disk_gb=args.max_disk_gb)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get('status') in ('BUDGET_INFEASIBLE', 'INCOMPLETE', 'ENGINEERING_EXCEPTION'):
        raise SystemExit(2)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'V4R {type(exc).__name__}: {exc}', file=sys.stderr)
        raise
