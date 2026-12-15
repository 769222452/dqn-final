"""Opt-in development design for paired comparisons. No access to policy outcomes.

The legacy F/M rejection rule stays frozen. Here F is in the historical fixed
hull and M in the empirical morph hull outside the fixed hull. These are
sampling strata, not claims of physical feasibility. Each stratum is balanced
across occupied cells, not drawn uniformly by area.
"""
from collections import Counter, defaultdict
from dataclasses import asdict
import numpy as np

from target_rl.plan_identity import content_hash
from target_rl.scenario import scenario
from .contracts import region, STRATA, _inside_batch
from .paired_evidence import validate_manifest

NAME = 'paired-cells-v1'
TRAIN = {seed: (130000 + 1000*i, 130399 + 1000*i)
         for i, seed in enumerate((17, 23, 41, 59, 83))}
DEV = (140000, 140399)
CELL = 20.
PROPOSALS = 65536


def role(seeds):
    if tuple(seeds) == DEV:
        return 'development', None
    for fit_seed, values in TRAIN.items():
        if tuple(seeds) == values:
            return 'train', fit_seed
    raise ValueError('unregistered paired design cohort')


def _draw(cfg, start):
    r = region(cfg)
    axes = cfg['targets']['v2']['grid']
    lower, upper = np.array([[axes[k][i] for k in ('D', 'V')] for i in (0, 1)])
    vertices = np.array(r['fixed_hull'] + r['morph_hull'])
    rng = np.random.default_rng([20261215, start])
    proposals = rng.uniform(np.maximum(lower, vertices.min(axis=0)),
                            np.minimum(upper, vertices.max(axis=0)), size=(PROPOSALS, 2))
    points = np.round(proposals, 3)
    fixed = _inside_batch(r['fixed_hull'], points)
    morph = _inside_batch(r['morph_hull'], points)
    out = {}
    for label, mask in [('F', fixed), ('M', morph & ~fixed)]:
        bins = defaultdict(list)
        for d, v in dict.fromkeys(map(tuple, points[mask])):
            bins[(int((d-lower[0])//CELL), int((v-lower[1])//CELL))].append((float(d), float(v)))
        draw = []
        # Randomize cell order on each pass. Within each cell the draw order
        # of the independent proposals is already random.
        while len(draw) < 400:
            available = [cell for cell, points_in_cell in bins.items() if points_in_cell]
            if not available:
                raise ValueError('insufficient distinct targets; do not duplicate or relax bounds')
            for j in rng.permutation(len(available)):
                draw.append(bins[available[j]].pop())
                if len(draw) == 400:
                    break
        out[label] = draw
    return out


def coverage(cases, cfg):
    """Fail before launch when a whole stratum fits inside one tolerance box."""
    groups = {}
    for label in STRATA:
        xy = np.asarray([(c['target']['range_km'], c['target']['speed_mps'])
                         for c in cases if c['case_id'].endswith('_'+label)])
        if not len(xy) or not np.isfinite(xy).all():
            raise ValueError('missing or invalid stratum')
        span = np.ptp(xy, axis=0)
        diam = 2*np.array([cfg['hit'][k] for k in ('range_km','speed_mps')])
        if np.all(span <= diam):
            raise ValueError(f'{label}: all targets fit a single tolerance box')
        lower = [cfg['targets']['v2']['grid'][k][0] for k in ('D','V')]
        counts = Counter(map(tuple, np.floor((xy-lower)/CELL)))
        groups[label] = dict(n=len(xy), span=span.tolist(), occupied_cells=len(counts),
                             maximum_cell_count=max(counts.values()))
    return groups


def design(cfg, seeds, stage):
    split, fit_seed = role(seeds)
    if (split, stage) not in [('train', 'collect'), ('development', 'evaluate')]:
        raise ValueError('wrong split for paired design')
    lo, hi = seeds
    if any(not (hi < a or lo > b) for a,b in cfg['v4r']['splits'].values()):
        raise ValueError('cohort overlaps a configured split')
    coords = _draw(cfg, lo)
    cases = []
    for index, seed in enumerate(range(lo, hi+1)):
        sc = scenario(cfg['disturbance']['main_level'], seed, cfg)
        for label in ('F', 'M'):
            d, v = coords[label][index]
            name = f'{NAME}_{seed}_{label}'
            cases.append(dict(case_id=f'ld_{seed}_{label}', scenario_id=f'{sc.level}_{seed}',
                              target_id=name, stratum=STRATA[label], scenario=asdict(sc),
                              target=dict(name=name, range_km=d, speed_mps=v)))
    validate_manifest(cases, [stage])
    if len({(c['target']['range_km'],c['target']['speed_mps']) for c in cases}) != 800:
        raise ValueError('target duplication')
    return cases, dict(name=NAME, split=split, fit_seed=fit_seed, seeds=list(seeds),
                       cases_sha256=content_hash(cases), cell_width_km_mps=CELL,
                       proposals=PROPOSALS, coverage=coverage(cases, cfg))


def verify_repeat(policy, binding):
    key = (policy.get('fit_identity') or {}).get('target_design')
    if key != binding:
        raise ValueError('repeated cohort changed target design or manifest')
