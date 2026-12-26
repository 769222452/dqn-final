"""Fresh paired OPEN student flights before admission. No labels or fit outcomes."""
from math import isfinite

from . import contract as t, open_design as grid, space
from .contract import c, check, digest


N = 12
OFFSET = dict(screen=58600000, diagnostic=58700000)
REFUSALS = ('CERTIFICATION_REJECTED', 'EXECUTION_REJECTED', 'AERODYNAMIC_MODEL_DOMAIN_EXIT')
FAILURES = REFUSALS + ('PHYSICAL_CONSTRAINT_VIOLATION',)
SPEC = dict(schema='adaptive17/return-panel/3', n=N, fields=OFFSET, stride=grid.REGISTRY_LIMIT,
            admission='preserve every observed hit of the retained parent in addition to the original gate',
            arms=['collector','imitation','proposal'], imitation='jointly protected imitation heads',
            choose='proposal must pass vs both and any fit veto; imitation fallback only '
                   'without a fit challenge; otherwise carry collector',
            coordinate_seed=grid.SEED, mode=c.NET, test_access=False,
            first=dict(current=8, center=4), later=dict(current=6, center=2, past=4),
            rotation='cover current and preceding block in four rounds, revisit older tiles separately',
            gate='zero lost parent hits, nondecreasing hits and mean G, no new physical event, '
                 'interruption or refusal class on any pair')


def _tiles(depths, r, split, suite):
    check(space.CENTER_ONLY and type(r) is int and 1 <= r <= grid.ROUNDS, 'invalid screen round')
    block, phase = divmod(r-1, grid.REPEATS)
    current, past = depths['current'], depths['past']
    opened = past + current
    check(depths['block'] == block+1 and len(current) == grid.WIDTH and len(past) == block*grid.WIDTH
          and opened[:grid.WIDTH] == list(grid.SEED_TILES), 'wrong screen frontier')
    known = frozenset(grid.CENTER_TILES)
    for start in range(0, len(opened), grid.WIDTH):
        batch = tuple(opened[start:start+grid.WIDTH])
        check(batch in grid._choices(known), 'invalid screen tiles')
        known = known.union(batch)

    def rotate(tiles, start, count):
        order = sorted(tiles, key=lambda k: digest([grid.SEED, split, suite, block, k]))
        return [order[i % len(order)] for i in range(start, start+count)]

    quota = SPEC['later' if past else 'first']
    fresh = rotate(current, phase*quota['current'], quota['current'])
    # Cycle through all four center strata before repeating a stratum, then
    # move to its next sub-tile. The first block covers all 16 center tiles.
    center = []
    for i in range(phase*quota['center'], (phase+1)*quota['center']):
        j, k = divmod(i, len(grid.CENTER))
        bucket = [tile for tile in grid.CENTER_TILES if grid.cell(tile) == grid.CENTER[k]]
        center.extend(rotate(bucket, j, 1))
    if not past:
        # Short diagnostic prefixes also rotate the center stratum.
        center = center[phase:] + center[:phase]
        return [tile for i, cell in enumerate(center) for tile in (fresh[2*i], cell, fresh[2*i+1])]
    # Three per round cover the previous twelve. Use the fourth slot for
    # earlier history as soon as a second historical block exists.
    recent, older = past[-grid.WIDTH:], past[:-grid.WIDTH]
    old = rotate(recent, phase*3, 3 if older else 4)
    if older:
        old.extend(rotate(older, phase, 1))
    return [tile for i, cell in enumerate(center) for tile in
            (fresh[3*i], cell, fresh[3*i+1], old[2*i], fresh[3*i+2], old[2*i+1])]


def sample(depths, r):
    """Claim the returned manifest once, then fly both frozen NET policies on it."""
    tiles = _tiles(depths, r, 'screen', 0)
    check(len(tiles) == len(set(tiles)) == N, 'screen quota drift')
    return grid._draw(tiles, r, 'screen', OFFSET['screen'] + r*grid.REGISTRY_LIMIT)


def diagnostic(depths, r, n=4, *, suite=0):
    """Small local probes on their own fields. Use a new suite for an independent draw."""
    check(type(n) is int and 1 <= n <= N and type(suite) is int and
          0 <= suite < grid.REGISTRY_LIMIT//N, 'invalid diagnostic suite')
    tiles = _tiles(depths, r, 'diagnostic', suite)
    offset = OFFSET['diagnostic'] + r*grid.REGISTRY_LIMIT + suite*N
    return grid._draw(tiles[:n], r, 'diagnostic', offset)


def _paired(points, reference, updated):
    """The worker validates dynamics. Recheck the ordered identities before aggregation."""
    check(0 < len(points) == len(reference) == len(updated) <= N, 'screen denominator')
    split, r = points[0]['split'], points[0]['curriculum_round']
    check(split in OFFSET and (split == 'diagnostic' or len(points) == N)
          and type(r) is int and 1 <= r <= grid.ROUNDS, 'foreign screen manifest')
    first = points[0]['case']['scenario']['seed']
    shift = first - OFFSET[split] - r*grid.REGISTRY_LIMIT
    check(shift == 0 or (split == 'diagnostic' and shift % N == 0 and
                         0 < shift <= grid.REGISTRY_LIMIT-N), 'foreign screen fields')
    t.claim(points, set())
    actors = [arm[0]['controller'].get('policy_sha256') for arm in (reference, updated)]
    check(all(isinstance(actor, str) and actor for actor in actors), 'missing screen actor')
    for i, (p, a, b) in enumerate(zip(points, reference, updated, strict=True)):
        case, seed = p['case'], first+i
        key = f'cv17_{split}_{seed}_0'
        check(p['split'] == case['split'] == split and p['curriculum_round'] == r
              and p['generation'] == grid.ORIGIN+r and grid.valid_fit(p)
              and case['case_id'] == case['target_id'] == case['target']['name'] == key
              and case['scenario_id'] == f'L2_{seed}' and case['stream'] == c.SEED and case['slot'] == 0
              and case['scenario'] == c.asdict(c.scenario('L2', seed, c.CFG)), 'changed screen case')
        for row, actor in zip((a, b), actors, strict=True):
            check(row['case_id'] == key and row['scenario_id'] == case['scenario_id']
                  and row['level'] == 'L2' and type(row['seed']) is int and row['seed'] == seed
                  and row.get('target', key) == key and row['target_range_km'] == p['range_km']
                  and row['target_speed_mps'] == p['speed_mps']
                  and row.get('method', c.NET) == row['controller'].get('kind', c.NET) == c.NET
                  and 'teacher_sha256' not in row['controller']
                  and row['controller'].get('policy_sha256') == actor, 'unpaired screen flight')
            category = row['failure_category']
            check(all(type(row[k]) is bool for k in ('hit', 'failed', 'physical_violation'))
                  and type(row['G']) in (float, int) and -4 <= row['G'] <= 1
                  and type(row['min_margin']) in (float, int) and isfinite(row['min_margin'])
                  and type(row['n_switches']) is int and row['n_switches'] >= 0
                  and category in ('COMPLETED_HIT', 'COMPLETED_MISS') + FAILURES
                  and row['hit'] == (category == 'COMPLETED_HIT')
                  and row['failed'] == (category in FAILURES)
                  and row['physical_violation'] == (category == 'PHYSICAL_CONSTRAINT_VIOLATION'),
                  'invalid screen outcome')


def protect_admission(gate):
    """Keep all existing rejection reasons. A net gain cannot offset a lost parent hit."""
    check(type(gate["lost"]) is int and gate["lost"] >= 0 and
          gate["accepted"] is (not gate["reasons"]), "inconsistent admission gate")
    if gate["lost"] and "PARENT_HIT_LOSS" not in gate["reasons"]:
        return dict(gate, accepted=False, reasons=gate["reasons"]+["PARENT_HIT_LOSS"])
    return gate


def assess(points, reference, updated):
    """Compare sequential.outcome rows. A rescue never compensates for a lost hit."""
    _paired(points, reference, updated)
    return paired_result(reference, updated, digest(points))


def paired_result(reference, updated, plan_digest):
    """Common loss and safety vetoes after each split's own identity checks."""
    parent, candidate = t.metrics(reference), t.metrics(updated)
    pairs = list(zip(reference, updated, strict=True))
    lost = [a['case_id'] for a, b in pairs if a['hit'] and not b['hit']]
    rescued = [a['case_id'] for a, b in pairs if b['hit'] and not a['hit']]
    reasons = []
    if lost:
        reasons.append('PARENT_HIT_LOSS')
    if candidate['hits'] < parent['hits']:
        reasons.append('HIT_REGRESSION')
    if candidate['mean_G'] < parent['mean_G']:
        reasons.append('RETURN_REGRESSION')
    if any(b['physical_violation'] and not a['physical_violation'] for a, b in pairs):
        reasons.append('NEW_PHYSICAL_EVENT')
    if any(b['failed'] and not a['failed'] for a, b in pairs):
        reasons.append('INTERRUPT_REGRESSION')
    for category in REFUSALS:
        if any(b['failure_category'] == category != a['failure_category'] for a, b in pairs):
            reasons.append(category)
    return dict(passed=not reasons, reasons=reasons, plan_digest=plan_digest,
                parent_metrics=parent, candidate_metrics=candidate,
                lost=len(lost), rescued=len(rescued), lost_ids=lost, rescued_ids=rescued)
