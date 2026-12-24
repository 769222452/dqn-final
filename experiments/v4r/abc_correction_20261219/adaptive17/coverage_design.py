"""Area-stratified curriculum. No evaluation outcome is an input to sampling."""
from collections import Counter
from copy import deepcopy
from math import ceil, nextafter
import random

from . import contract as t, curriculum_design as old, space
from .contract import c, ca, check, digest

CENTER, SIDES = old.CENTER, old.SIDES
CORNERS = {f"{x}_{y}": (x, y) for x in ("short", "long") for y in ("slow", "fast")}
ROUNDS, ORIGIN, LIMIT, WORKERS = 12, 11, 3, 48
FIT, HOLD, PER_TILE = 320, 32, 12
SEED = 20261224541
OFFSET = dict(fit=54100000, hold=54200000, admit=54300000, evaluation=54400000)
BOUNDS = (2187.5, 2312.5, 1325., 1575.)
STEP = (12.5, 25.)
MIN_FIT = 10
MIN_ADMIT = 12


def _axis(i, low, high):
    if i < 3:
        return low, 3-i
    if i >= 7:
        return high, i-6
    return None, 0


def grid():
    tiles, regions = {}, {}
    for i in range(10):
        for j in range(10):
            x, dx = _axis(i, 'short', 'long')
            y, dy = _axis(j, 'slow', 'fast')
            depth = max(dx, dy)
            direction = f'{x}_{y}' if x and y else x or y or 'center'
            key = direction+str(depth) if depth else f'r0{int(i>=5)}v0{int(j>=5)}'
            tile = f'x{i}y{j}'
            a, b = BOUNDS[0]+STEP[0]*i, BOUNDS[2]+STEP[1]*j
            tiles[tile] = dict(cell=key, bounds=[a, a+STEP[0], b, b+STEP[1]])
            regions.setdefault(key, dict(direction=direction, depth=depth, tiles=[]))['tiles'].append(tile)
    return tiles, regions


TILES, CELLS = grid()
AREA = {k:len(v['tiles']) for k,v in CELLS.items()}
PRIOR = {k:(ORIGIN+1)*40 if k in CENTER else 0 for k in CELLS}
EVAL_N = len(TILES)*PER_TILE
MAX_ADMIT = max(192, MIN_ADMIT*len(CELLS))
MAX_FLIGHTS = ROUNDS*(2*(FIT+HOLD)+2*MAX_ADMIT)+(ROUNDS-1)*FIT+EVAL_N
GATE = dict(t.SPEC['gate'], quota='at least 12 per open region, then equalize task density')
SPEC = ca.json_value(dict(
    schema='adaptive17/coverage/1', seed=17, coordinate_seed=SEED, workers=WORKERS, rounds=ROUNDS,
    start_generation=ORIGIN, physical='unchanged sequential center', fields=OFFSET,
    domain=BOUNDS, step=STEP, tiles=TILES, cells=CELLS, prior_fit=PRIOR, corners=CORNERS,
    minimum_fit=MIN_FIT, maximum_fit='max(minimum, ceil(2*area share*320))',
    allocation='minimize cumulative fit tasks per unit area, deterministic rotating ties',
    within_region='tile quotas differ by at most one, independent uniform within half-open tiles',
    fit=FIT, hold=HOLD, fit_weights='50/50 current/history, region area among eligible regions',
    admit='max(192, 12 times open regions)', gate=GATE, max_new_flights=MAX_FLIGHTS,
    scheduling='retained actor, fresh fit tasks, n>=10 and >=90% and no interruption or violation',
    dependencies='center and immediate frontier; corners additionally require both adjacent bands at requested depth',
    evaluation=dict(roles=['champion'], per_tile=PER_TILE, n=EVAL_N, all_unopened_included=True),
    test_access=False))


def depths(initial=1):
    if initial == LIMIT:
        return dict.fromkeys((*SIDES, *CORNERS), LIMIT)
    check(initial == 1, 'invalid initial stage')
    return {**dict.fromkeys(SIDES, 1), **dict.fromkeys(CORNERS, 0)}


def active(d):
    check(set(d)==set(depths()) and all(type(v) is int and int(k in SIDES)<=v<=LIMIT
          for k,v in d.items()) and all(d[k]<=min(d[x],d[y]) for k,(x,y) in CORNERS.items()),
          'invalid rectangular curriculum frontier')
    return sorted(k for k,v in CELLS.items() if v['depth']<=d.get(v['direction'],0))


def allocate(d, r, split, prior):
    """Floor first, then level attempt counts per unit area. No hit-dependent replacements."""
    keys = active(d)
    check(split in ('fit','hold','admit') and type(r) is int and 1<=r<=ROUNDS,
          'invalid allocation request')
    check(set(prior)==set(CELLS) and all(type(n) is int and n>=PRIOR[k] for k,n in prior.items())
          and sum(prior.values())==sum(PRIOR.values())+(r-1)*FIT
          and not any(prior[k] for k in set(CELLS)-set(keys)), 'missing or inconsistent fit ledger')
    floor, budget = dict(fit=(MIN_FIT,FIT), hold=(1,HOLD),
                         admit=(MIN_ADMIT,max(192,MIN_ADMIT*len(keys))))[split]
    area = sum(AREA[k] for k in keys)
    counts = dict.fromkeys(keys, floor)
    history = prior if split=='fit' else dict.fromkeys(keys,0)
    caps = {k:max(floor,ceil(2*budget*AREA[k]/area)) if split=='fit' else budget for k in keys}
    tie = {k:(i-r+1)%len(keys) for i,k in enumerate(keys)}
    # Integer comparison: tile counts are 1, 3, 4 or 5 and all divide 60.
    for _ in range(budget - floor*len(keys)):
        k = min((k for k in keys if counts[k]<caps[k]),
                key=lambda k: ((history[k]+counts[k])*(60//AREA[k]),tie[k]))
        counts[k] += 1
    check(sum(counts.values())==budget and min(counts.values())>=floor, 'infeasible cell floors')
    return counts


def sample(d, r, split, groups=None, *, prior=None):
    check(space.CENTER_ONLY, 'requires center source')
    if split=='evaluation':
        check(r==0 and d==depths(LIMIT) and prior is None, 'evaluation must cover full rectangle')
        counts = {k:PER_TILE*AREA[k] for k in CELLS}
    else:
        counts = allocate(d,r,split,prior)
    check((split=='admit' and groups is not None and set(groups)==set(counts))
          or (split!='admit' and groups is None), 'bad admission strata')
    offset = OFFSET[split]+r*2000
    rng = random.Random(SEED+offset)
    draws = []
    for k in sorted(counts):
        tiles = list(CELLS[k]['tiles'])
        rng.shuffle(tiles)
        draws.extend((k,tiles[i%len(tiles)]) for i in range(counts[k]))
    rng.shuffle(draws)
    rows = []
    for i,(k,tile) in enumerate(draws):
        a,b,u,v = TILES[tile]['bounds']
        x = min(a+(b-a)*rng.random(),nextafter(b,a))
        y = min(u+(v-u)*rng.random(),nextafter(v,u))
        seed = offset+i
        name = f'cv17_{split}_{seed}_0'
        target = dict(name=name,range_km=x,speed_mps=y)
        case = dict(case_id=name,target_id=name,scenario_id=f'L2_{seed}',scenario=c.asdict(
            c.scenario('L2',seed,c.CFG)),slot=0,split=split,stream=17,target=target)
        row = dict(cell=k,tile=tile,direction=CELLS[k]['direction'],depth=CELLS[k]['depth'],
                   generation=ORIGIN+r if r else 0,curriculum_round=r,case=case,
                   range_km=x,speed_mps=y,split=split)
        if groups is not None:
            row.update(admission_group=groups[k],
                       protected_quota=counts[k] if groups[k] in space.PROTECTED_GROUPS else 0)
        rows.append(row)
    return ca.json_value(rows)


def expansion(d, r, core, stats):
    keys=active(d)
    check(set(keys)==set(stats) and 1<=r<=ROUNDS, 'incorrect progression inputs')
    nxt=d.copy()
    blockers={}
    for side,n in d.items():
        if n>=LIMIT or r==ROUNDS:
            continue
        required=[side+str(n)] if n else []
        if side in CORNERS:
            required.extend(axis+str(n+1) for axis in CORNERS[side])
        failed=[] if old._mastered(core) else ['center']
        failed.extend(k for k in required if k not in stats or not old._mastered(stats[k]))
        if failed:
            blockers[side]=failed
        else:
            nxt[side]+=1
    active(nxt)
    return nxt,blockers


def observe(d,r,fit,roles,history,model):
    prior=history[-1]['fit_totals'] if history else PRIOR
    check(len(history)==r-1 and d==(history[-1]['next_depths'] if history else depths())
          and fit==sample(d,r,'fit',prior=prior), 'coverage ledger changed')
    snap=old.fit_snapshot(d,r,fit,roles,history,model,active(d))
    nxt,blockers=expansion(d,r,snap['core_fit'],snap['fit_metrics'])
    totals=deepcopy(prior)
    for p in fit:
        totals[p['cell']]+=1
    return dict(snap,next_depths=nxt,blockers=blockers,fit_totals=totals)


def admission(snapshot,r,points,*,prior):
    check(points==sample(snapshot['depths'],r,'admit',snapshot['groups'],prior=prior),
          'modified coverage admission tasks')
    return old.assignment(snapshot,r,points)
