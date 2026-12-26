"""Fit-only task discovery. Grid occupancy is empirical evidence, never a reachability proof."""
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
from hashlib import sha256
import itertools
import json
import math
import os
from pathlib import Path
import random
import tarfile
from .arm import FIXED, MORPH


# center17's outer candidate, low-speed and short-range teacher witnesses,
# and a historical (2516.888, 1757.037) hit used to set the upper bounds only.
# One bin spans five full range tolerance widths and one speed tolerance width.
BOUNDS = (1950, 2550, 1100, 1800)
STEP = (50, 50)
SHAPE = (12, 14)
SEED = 202612240017
PROFILE = os.environ.get("ADAPTIVE17_PROFILE", "wide")
if PROFILE not in ("wide", "center"):
    raise ValueError("unknown Adaptive17 profile")
CENTER_ONLY = PROFILE == "center"
PER_CELL = 168 if CENTER_ONLY else 4
if CENTER_ONLY:
    # Exactly the original Center17 box. Split into four equal-area strata.
    BOUNDS, STEP, SHAPE = (2225, 2275, 1400, 1500), (25, 50), (2, 2)
    SEED = 20261224011700
MIN_N = 10
LIMIT = 12
NO_GROWTH = 3
STATES = ("UNKNOWN", "PROVISIONAL", "LEARNABLE", "MASTERED", "PROVEN_INFEASIBLE")
DIRECTIONS = {"short": (-1, 0), "long": (1, 0), "slow": (0, -1), "fast": (0, 1),
              "short_slow": (-1, -1), "short_fast": (-1, 1),
              "long_slow": (1, -1), "long_fast": (1, 1)}
HISTORY_SHA = "4617bc7f9b74427733eca843593b86d64ea20ffff8fbd702f80e9c3ab7df56c2"
# This historical admission case sets an upper search bound only. No training
# proposal is centered on it and no historical gate result counts as a fit hit.
UPPER_BOUND_SOURCE = dict(path="curriculum_ops/历史航程与末速核验.md",
                          sha256="54121c9bce70e7e7711898fb128ea77733bf426753a401107ea0f8c0009cb9bd",
                          case_id="l2d17_gate03_44700421_0", range_km=2516.888431, speed_mps=1757.037208)
COURSE = dict(manifest="af9ac6231993e611eb66590730df61ab924b2c1615fcec1daea9b23dd4077fa9",
              archive="1845444a19d70c682512ad6f8d474050c49fa061198e03817d53edc858ea6fcd",
              receipt="84aff4b855eee91ce8840ac2f057d154f9a52973e9bca627366c220bf89d52b8",
              protocol="839fb9b4e0042b799827f65bf566b87b0bb173410a0c7b2f8d7a00dceed9b768",
              actor="10754cbb311303702c06fe6c425e426f0c3b81f382b92a29e05259b47ec3dd47")
# First matching ref hit in each of the four center cells, from the fit packet only.
EXEMPLARS = (
    (46170000, 2243.117484440427, 1470.5031175968873, "57d093579f964826e299e0754c9e479efafb285a4b880f8036c25e7d433e413c"),
    (46170001, 2259.8133061083313, 1403.2837064591715, "5ce48ecf4c5536f3470bce50a89d67392e78b1812a7e9221dfb46582294863ad"),
    (46170004, 2260.2582243207767, 1472.7370415251987, "cafc5c1dafcfaf7982423a295db52790a2228f156b2791bfc29e008548631e4f"),
    (46170011, 2236.591259524942, 1409.2866804027078, "6312c68da4a6264a93c0db51a07d9f36e5133123c5d830a2f0b0bab6a06d3736"),
)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _key(i, j):
    return f"r{i:02d}v{j:02d}"


def locate(s, v):
    lo, hi, low, high = BOUNDS
    if CENTER_ONLY:
        _require(s < hi and v < high, "outside center domain")
    _require(lo <= s <= hi and low <= v <= high, "outside candidate grid")
    return _key(min(SHAPE[0] - 1, int((s - lo) / STEP[0])),
                min(SHAPE[1] - 1, int((v - low) / STEP[1])))


def wilson(hits, n):
    """Descriptive 95% Wilson interval. Sampling is adaptive on the fit side."""
    _require(0 <= hits <= n, "bad denominator")
    if not n:
        return [None, None]
    z = 1.959963984540054
    center = hits + z * z / 2
    half = z * math.sqrt(hits * (1 - hits / n) + z * z / 4)
    return [max(0., (center - half) / (n + z * z)), min(1., (center + half) / (n + z * z))]


def verify_course(path):
    """Local preflight against curriculum_ops/course17_20261223/output. Never use hold/dev."""
    path = Path(path)
    raw = (path / "manifest.json").read_bytes()
    _require(sha256(raw).hexdigest() == COURSE["manifest"], "course manifest changed")
    cases = {v["case"]["scenario"]["seed"]: v["case"] for v in json.loads(raw)["cases"]
             if v["metadata"]["split"] == "fit" and v["metadata"]["zone"] == "center"}
    packet = path / "fit.tar"
    _require(sha256(packet.read_bytes()).hexdigest() == COURSE["archive"], "course fit changed")
    with tarfile.open(packet, "r:") as t:
        raw = t.extractfile("receipt.json").read()
        _require(sha256(raw).hexdigest() == COURSE["receipt"], "course receipt changed")
        receipt = json.loads(raw)
        _require(receipt["tag"] == "fit" and receipt["protocol"] == COURSE["protocol"]
                 and receipt["actors"]["ref"] == COURSE["actor"], "course protocol")
        selected = {}
        for r in receipt["rows"]:
            seed = r["seed"]
            if r["role"] != "ref" or seed not in cases or not r["hit"]:
                continue
            case = cases[seed]
            s, v = _xy(case["target"])
            data = t.extractfile(f"flights/ref/{seed}.json.gz").read()
            obj = json.loads(gzip.decompress(data))
            row = obj["data"]["row"]
            _require(sha256(data).hexdigest() == r["sha"] and obj["case"] == case
                     and case["split"] == obj["tag"] == "fit" and obj["role"] == "ref"
                     and obj["actor"] == r["actor"] == COURSE["actor"] and obj["protocol"] == COURSE["protocol"]
                     and row["seed"] == seed and row["level"] == "L2" and row["hit"]
                     and row["failure_category"] == "COMPLETED_HIT", "course fit witness")
            selected.setdefault(locate(s, v), (seed, s, v, r["sha"]))
        _require(len(cases) == 96 and tuple(selected.values()) == EXEMPLARS, "wrong center exemplars")
    return deepcopy(COURSE)


def _priors():
    raw = (Path(__file__).resolve().parents[1] / "inputs/core_history.json").read_bytes()
    _require(sha256(raw).hexdigest() == HISTORY_SHA, "training teacher screen changed")
    obj = json.loads(raw)
    rows = defaultdict(list)
    for r in obj["evidence"]:
        rows[r["key"]].append(r)
    points = []
    for key, trials in sorted(rows.items()):
        hits = sum(r["hit"] for r in trials)
        _require(len(trials) == len({r["seed"] for r in trials}) == 8 and hits == obj["hits"][key]
                 and len({(r["D"], r["V"]) for r in trials}) == 1, "training teacher evidence")
        if hits >= 6:
            points.append(dict(key=key, group="core" if key in obj["chosen"] else "secondary",
                               range_km=trials[0]["D"], speed_mps=trials[0]["V"],
                               hits=hits, n=len(trials), trials=trials))
    for seed, s, v, digest in EXEMPLARS:
        key = f"c17_fit_center_{seed - 46170000:03d}_{seed}_0"
        trial = dict(case_id=key, seed=seed, source="course17/fit/ref", hit=True, record_sha256=digest)
        points.append(dict(key=key, group="center17", range_km=s, speed_mps=v, hits=1, n=1, trials=[trial]))
    return points


def _xy(p):
    return p["range_km"], p["speed_mps"]


def _grid():
    cells = {}
    for i, j in itertools.product(range(SHAPE[0]), range(SHAPE[1])):
        s, v = BOUNDS[0] + i * STEP[0], BOUNDS[2] + j * STEP[1]
        cells[_key(i, j)] = dict(index=[i, j], bounds=[s, s + STEP[0], v, v + STEP[1]],
                                 status="UNKNOWN", prior=[], core=False, evidence=[], history=[],
                                 directions={}, global_n=0, witnesses=0, teacher_n=0, teacher_hits=0,
                                 student_n=0, student_hits=0, student_ci95=[None, None],
                                 teacher_only=0, student_only=0, ever_mastered=False)
    return cells


def initialize():
    if CENTER_ONLY:
        cells = _grid()
        for c in cells.values():
            c["core"] = True
            c["history"].append(dict(stage="prior", generation=-1, status="UNKNOWN",
                                     reason="protected stratum, no inherited observations"))
        return dict(schema="adaptive17/space/center/1", cells=cells, generation=-1,
                    policy_hash=None, history=[], stagnant=0, stop=False, refreshed=False,
                    overlaps=[], prior_sources={},
                    settings=dict(bounds=list(BOUNDS), step=list(STEP), shape=list(SHAPE),
                                  seed=SEED, min_n=MIN_N, min_rate=.9, generation_limit=LIMIT,
                                  no_growth=None, global_cells=len(cells), shares_pct={"center": 100},
                                  independent_per_cell=PER_CELL, eligible_witnesses=2,
                                  interpretation="Fixed Center17 rectangle. Equal counts in four strata."))
    cells, priors = _grid(), _priors()
    overlaps = []
    for a, b in itertools.combinations(priors, 2):
        # Intersection as a fraction of one 10 km x 50 m/s tolerance box.
        dx, dy = (abs(x - y) for x, y in zip(_xy(a), _xy(b)))
        fraction = max(0, 10 - dx) * max(0, 50 - dy) / 500
        if fraction:
            overlaps.append(dict(keys=[a["key"], b["key"]], fraction=fraction))
    for p in priors:
        c = cells[locate(*_xy(p))]
        c["prior"].append(p)
        c["core"] |= p["group"] in ("core", "center17")
        c["status"] = "PROVISIONAL"
    for c in cells.values():
        c["history"].append(dict(stage="prior", generation=-1, status=c["status"],
                                 reason="historical proposal only" if c["prior"] else "no evidence"))
    return dict(schema="adaptive17/space/2", cells=cells, generation=-1, policy_hash=None, history=[],
                stagnant=0, stop=False, refreshed=False, overlaps=overlaps,
                prior_sources=dict(core_history_sha256=HISTORY_SHA, course17=deepcopy(COURSE),
                                   upper_bound_only=deepcopy(UPPER_BOUND_SOURCE)),
                settings=dict(bounds=list(BOUNDS), step=list(STEP), shape=list(SHAPE), seed=SEED,
                              min_n=MIN_N, min_rate=.9, generation_limit=LIMIT, no_growth=NO_GROWTH,
                              global_cells=len(cells),
                              shares_pct={"retain": 35, "learn": 35, "frontier": 15, "global": 15},
                              independent_per_cell=PER_CELL, eligible_witnesses=2,
                              interpretation="Historical witnesses guide proposals only. No impossibility proofs."))


def _rng(generation, split):
    streams = ("fit", "hold", "admit", "refresh", "independent")
    return random.Random(SEED + 100 * generation + streams.index(split))


def _draw(rng, cells, cell, source, origin=None, direction=None):
    c = cells[cell]
    a, b, x, y = c["bounds"]
    anchor = None
    # Densify near observed hit/miss boundaries, while retaining full-cell draws.
    if source in ("retain", "learn"):
        if c["prior"] and (not c["witnesses"] or rng.random() < .35):
            anchor = rng.choice(c["prior"])
        elif 0 < c["witnesses"] < len(c["evidence"]) and rng.random() < .5:
            anchor = rng.choice([r for r in c["evidence"] if r["witness"]])
        if anchor:
            s, v = _xy(anchor)
            a, b, x, y = max(a, s - 10), min(b, s + 10), max(x, v - 12.5), min(y, v + 12.5)
    # Avoid a floating-point round-up onto the right edge of a half-open bin.
    s = min(math.nextafter(b, a), rng.uniform(a, b))
    v = min(math.nextafter(y, x), rng.uniform(x, y))
    return dict(cell=cell, range_km=s, speed_mps=v, source=source, origin=origin, direction=direction,
                anchor=(anchor.get("key") or anchor["case_id"]) if anchor else None)


def independent():
    """An isolated uniform panel. No history, policy or adaptive state is consulted."""
    rng, cells = _rng(0, "independent"), _grid()
    return [_draw(rng, cells, k, "independent") for k in sorted(cells) for _ in range(PER_CELL)]


def confirmation(state, n_per_cell=MIN_N):
    """New post-freeze diagnostic cases, distinct from the independent evaluation."""
    _require(n_per_cell >= MIN_N and not state["refreshed"], "confirmation plan")
    rng, cells = _rng(0, "refresh"), state["cells"]
    return [_draw(rng, cells, k, "refresh") for k in sorted(cells)
            if cells[k]["witnesses"] for _ in range(n_per_cell)]


def _fronts(cells):
    edges = []
    for origin, c in sorted(cells.items()):
        if c["witnesses"] < 2 and not c["core"]:
            continue
        i, j = c["index"]
        for direction, (di, dj) in DIRECTIONS.items():
            k = _key(i + di, j + dj)
            if k not in cells or cells[k]["witnesses"] >= 2 or cells[k]["status"] == "PROVEN_INFEASIBLE":
                continue
            dry = c["directions"].get(direction, {}).get("dry_rounds", 0)
            # Penalize repeated misses on this directed edge only.
            strength = 3 if c["status"] == "MASTERED" else 2 if c["witnesses"] >= 2 else 1
            weight = strength / ((1 + dry) ** 2 * math.sqrt(1 + cells[k]["teacher_n"]))
            edges.append((k, origin, direction, weight))
    return edges


def _global(rng, cells, keys, n):
    # Fair full-grid sweeps. Tie-break by farthest point in normalized bin units.
    counts = {k: cells[k]["global_n"] for k in keys}
    for _ in range(n):
        floor = min(counts.values())
        pool = [k for k in keys if counts[k] == floor]
        covered = [cells[k]["index"] for k in keys if counts[k] > floor]
        if covered:
            dist = {k: min(math.dist(cells[k]["index"], x) for x in covered) for k in pool}
            farthest = max(dist.values())
            pool = [k for k in pool if dist[k] == farthest]
        k = rng.choice(pool)
        counts[k] += 1
        yield _draw(rng, cells, k, "global")


PROTECTED_GROUPS = ("core", "historical_mastered")
ADMISSION_GROUPS = PROTECTED_GROUPS + ("existing", "new", "unwitnessed")


def admission_groups(state, generation):
    """Freeze disjoint strata from fit evidence only. ARS cannot discover cells."""
    fresh = set()
    if state["history"] and generation == state["generation"]:
        last = state["history"][-1]
        _require(last["stage"] == "fit" and last["generation"] == generation, "admission fit snapshot")
        fresh.update(last["new_discovered"])
        first_hits = {k for k, c in state["cells"].items()
                      if min((r["generation"] for r in c["evidence"] if r["witness"]), default=-1) == generation}
        _require(fresh == first_hits, "inconsistent discovery history")
    groups = {}
    for k, c in sorted(state["cells"].items()):
        if c["core"]:
            groups[k] = "core"
        elif c["ever_mastered"] or c["status"] == "MASTERED":
            groups[k] = "historical_mastered"
        elif k in fresh:
            groups[k] = "new"
        else:
            groups[k] = "existing" if c["witnesses"] else "unwitnessed"
    return groups


def _admit(state, generation, n, focus, rng):
    cells = state["cells"]
    groups = admission_groups(state, generation)
    protected = sorted(k for k in groups if groups[k] in PROTECTED_GROUPS)
    work = sorted(set(focus) - set(protected))
    # Always examine every relevant cell. Rotate whole extra quotas when 10 per
    # protected cell plus one per focus cell would exceed the fixed budget.
    pool = protected + work
    _require(len(pool) <= n, "admission budget cannot cover all relevant cells")
    if protected:
        slots = min(len(protected), (n - len(pool)) // (MIN_N - 1))
        first = (generation * max(1, slots)) % len(protected)
        for key in protected[first:] + protected[:first]:
            pool.extend([key] * min(MIN_N - 1, n - len(pool)))
    while len(pool) < n:
        pool.append(rng.choice(work or protected))
    rng.shuffle(pool)
    counts = Counter(pool)
    return [dict(_draw(rng, cells, k, "admit"), admission_group=groups[k],
                 protected_quota=counts[k] if groups[k] in PROTECTED_GROUPS else None) for k in pool]


def propose(state, generation, n, split, focus=None):
    """All split streams are independent. The caller assigns disjoint L2 seeds."""
    _require(type(n) is int and n > 0 and generation >= 0 and split in ("fit", "hold", "admit"), "proposal")
    _require(not state["refreshed"], "frozen state")
    cells, rng = state["cells"], _rng(generation, split)
    if CENTER_ONLY:
        _require(generation <= LIMIT and state["schema"] == "adaptive17/space/center/1"
                 and n % 4 == 0 and len(cells) == 4 and all(c["core"] for c in cells.values()),
                 "invalid center cohort")
        admit = split == "admit"
        _require((admit and focus and set(focus) == set(cells)) or (not admit and focus is None),
                 "incomplete center coverage")
        draws = []
        for k in sorted(cells):
            for _ in range(n // 4):
                p = _draw(rng, cells, k, "admit" if admit else "center")
                if admit:
                    p.update(admission_group="core", protected_quota=n // 4)
                draws.append(p)
        rng.shuffle(draws)
        _require(len(set(map(_xy, draws))) == n, "duplicate center target")
        return draws
    keys = [k for k in sorted(cells) if cells[k]["status"] != "PROVEN_INFEASIBLE"]
    mastered = [k for k in keys if cells[k]["status"] == "MASTERED"]
    fallback = [k for k in keys if cells[k]["core"] or cells[k]["ever_mastered"]]
    if split == "admit":
        _require(focus and set(focus) <= set(keys), "missing or invalid admission focus")
        return _admit(state, generation, n, focus, rng)
    _require(focus is None, "unexpected fit or hold focus")
    retain = mastered or fallback or keys
    learn = [k for k in keys if cells[k]["status"] in ("LEARNABLE", "PROVISIONAL")] or retain
    nr, ng, nf = round(.35 * n), round(.15 * n), round(.15 * n)
    edges = _fronts(cells)
    if not edges:
        nf = 0
    draws, usage = [], Counter()
    for source, pool, size in (("retain", retain, nr), ("learn", learn, n - nr - ng - nf)):
        for _ in range(size):
            weights = []
            for k in pool:
                c = cells[k]
                gap = min(3, c["teacher_only"]) if source == "learn" else 0
                penalty = math.sqrt(1 + c["teacher_n"]) if source == "learn" and not c["witnesses"] else 1
                weights.append((1 + gap) / ((1 + usage[k]) ** 2 * penalty))
            k = rng.choices(pool, weights)[0]
            draws.append(_draw(rng, cells, k, source))
            usage[k] += 1
    directions = Counter()
    for _ in range(nf):
        weights = [w / ((1 + usage[k]) * (1 + directions[d])) for k, _, d, w in edges]
        k, origin, direction, _ = rng.choices(edges, weights)[0]
        draws.append(_draw(rng, cells, k, "frontier", origin, direction))
        usage[k] += 1
        directions[direction] += 1
    draws.extend(_global(rng, cells, keys, ng))
    rng.shuffle(draws)
    _require(len(draws) == len(set(map(_xy, draws))) == n, "duplicate target")
    return draws


def _outcome(flight, case, actor):
    """The driver also audits the full trace. Bind retained summaries to its exact task."""
    r = flight["row"]
    controller = r["controller"]
    _require(r["case_id"] == case["case_id"] and r["scenario_id"] == case["scenario_id"]
             and r["seed"] == case["scenario"]["seed"] and r["level"] == "L2"
             and (r["target_range_km"], r["target_speed_mps"]) == _xy(case["target"])
             and controller.get("policy_sha256") == actor and controller["morph"] is MORPH, "unpaired outcome")
    if FIXED:
        from .contract import ca
        _require(controller["geometry"] == ca.LOCK and r["n_switches"] == 0,
                 "fixed outcome changed geometry")
    _require(r["hit"] == (r["failure_category"] == "COMPLETED_HIT")
             and not (r["hit"] and (r["failed"] or r["physical_violation"])), "inconsistent hit")
    return dict(hit=r["hit"], failed=r["failed"], physical=r["physical_violation"],
                category=r["failure_category"], G=r["G"], dd=r["dD_km"], dv=r["dV_mps"],
                margin=r["min_margin"], switches=r["n_switches"], end=r["t_end"],
                policy_hash=actor, teacher_hash=controller.get("teacher_sha256"))


def _retain(state, generation, records, policy_hash, stage):
    cells = state["cells"]
    past = [r for c in cells.values() for r in c["evidence"]]
    ids, fields, goals = {r["case_id"] for r in past}, {r["seed"] for r in past}, set(map(_xy, past))
    expected = {}
    if stage == "fit" and any("source" not in r for r in records):
        expected = {_xy(p): p for p in propose(state, generation, len(records), "fit")}
    edges = defaultdict(list)
    for r in sorted(records, key=lambda x: x["case"]["case_id"]):
        k, case = r["cell"], r["case"]
        xy, sid, name = _xy(case["target"]), case["scenario"]["seed"], case["case_id"]
        _require(case["split"] == r.get("split", stage) == stage and case["scenario"]["level"] == "L2"
                 and r.get("generation", generation) == generation
                 and (r.get("range_km", xy[0]), r.get("speed_mps", xy[1])) == xy
                 and k == locate(*xy) and name not in ids and xy not in goals and sid not in fields,
                 "reused, mislabeled or unpaired task")
        ids.add(name)
        fields.add(sid)
        goals.add(xy)
        c = cells[k]
        _require((r.get("student") is None) == (policy_hash is None), "missing or unexpected student")
        student = _outcome(r["student"], case, policy_hash) if policy_hash else None
        info = dict(case_id=name, seed=sid, scenario=deepcopy(case["scenario"]), generation=generation,
                    range_km=xy[0], speed_mps=xy[1], policy_hash=policy_hash, student=student)
        if stage == "refresh":
            _require(c["witnesses"] and r.get("teacher") is None and r.get("source", stage) == stage,
                     "invalid post-freeze record")
            c.setdefault("refresh_evidence", []).append(info)
            continue
        teacher = _outcome(r["teacher"], case, None)
        witness = bool(teacher["hit"] or (student and student["hit"]))
        meta = r if "source" in r else expected.get(xy, {})
        source = meta.get("source", "fit")
        allowed = ("center",) if CENTER_ONLY else ("retain", "learn", "frontier", "global", "fit")
        _require(source in allowed, "non-fit sampling source")
        origin, direction = meta.get("origin"), meta.get("direction")
        if source == "frontier":
            i, j = cells[origin]["index"]
            dx, dy = DIRECTIONS[direction]
            _require(k == _key(i + dx, j + dy), "inconsistent frontier")
            edges[origin, direction].append(witness)
        c["global_n"] += int(source == "global")
        c["evidence"].append(dict(info, teacher=teacher, witness=witness, source=source, origin=origin,
                                  direction=direction, anchor=meta.get("anchor")))
    for (origin, direction), outcomes in edges.items():
        d = cells[origin]["directions"].setdefault(direction, dict(n=0, hits=0, dry_rounds=0, history=[]))
        d["n"] += len(outcomes)
        d["hits"] += sum(outcomes)
        d["dry_rounds"] = 0 if any(outcomes) else d["dry_rounds"] + 1
        d["history"].append(dict(generation=generation, n=len(outcomes), hits=sum(outcomes),
                                 dry_rounds=d["dry_rounds"]))


def _classify(c, generation, policy_hash, stage):
    rows = c["evidence"]
    c["teacher_n"] = len(rows)
    c["teacher_hits"] = sum(r["teacher"]["hit"] for r in rows)
    c["witnesses"] = sum(r["witness"] for r in rows)
    paired = [r for r in rows if r["student"] and r["policy_hash"] == policy_hash]
    c["teacher_only"] = sum(r["teacher"]["hit"] and not r["student"]["hit"] for r in paired)
    c["student_only"] = sum(not r["teacher"]["hit"] and r["student"]["hit"] for r in paired)
    current = c.get("refresh_evidence", []) if stage == "refresh" else paired
    students = [r["student"] for r in current]
    n, hits = len(students), sum(r["hit"] for r in students)
    failed = sum(bool(r["failed"] or r["physical"]) for r in students)
    previous = c["status"]
    if n >= MIN_N and 10 * hits >= 9 * n and not failed:
        status, reason = "MASTERED", "at least 10 current-policy trials, >=90% observed hit, no failures"
    elif c["witnesses"] >= 2:
        status, reason = "LEARNABLE", "two or more distinct fit witnesses, current mastery unsupported"
    elif c["witnesses"] or c["prior"]:
        status, reason = "PROVISIONAL", "single fit witness or historical prior only"
    else:
        status, reason = "UNKNOWN", "no hit evidence, no proof of infeasibility"

    # The map uses all fit evidence for this exact policy, or only the frozen
    # refresh panel. Changes in that map need not be observed changes in skill.
    # Compare only sufficiently sampled assessments which include fresh data.
    observed_n = sum(r["generation"] == generation for r in current)
    last = c.get("last_assessment")
    event = "NONE"
    if not observed_n:
        observation = "NOT_RETESTED" if any(r["student"] for r in rows) else "NEVER_OBSERVED"
    elif n < MIN_N:
        observation = "INSUFFICIENT"
    else:
        mastered = status == "MASTERED"
        observation = "MASTERED" if mastered else "BELOW_THRESHOLD"
        if mastered and not c["ever_mastered"]:
            event = "FIRST_MASTERY"
        elif last is not None and mastered != last["mastered"]:
            event = "REACQUIRED" if mastered else "LOSS"
        last = dict(stage=stage, generation=generation, policy_hash=policy_hash,
                    mastered=mastered, n=n, hits=hits, failed=failed)
    assessment = dict(observation=observation, observed_n=observed_n, mastery_event=event,
                      last_assessed_mastered=None if last is None else last["mastered"],
                      last_assessment=last)
    c.update(status=status, student_n=n, student_hits=hits, student_failed=failed,
             student_ci95=wilson(hits, n), ever_mastered=c["ever_mastered"] or status == "MASTERED",
             **assessment)
    c["history"].append(dict(stage=stage, generation=generation, policy_hash=policy_hash, previous=previous,
                             status=status, reason=reason, witnesses=c["witnesses"],
                             teacher_n=c["teacher_n"], teacher_hits=c["teacher_hits"],
                             student_n=n, student_hits=hits, student_failed=failed, **assessment))


def _update(state, generation, records, policy_hash, stage):
    new = deepcopy(state)
    _retain(new, generation, records, policy_hash, stage)
    cells = new["cells"]
    for c in cells.values():
        _classify(c, generation, policy_hash, stage)
    if stage == "refresh":
        sizes = {c["student_n"] for c in cells.values() if c["witnesses"]}
        _require(not sizes or (len(sizes) == 1 and min(sizes) >= MIN_N), "incomplete confirmation")
    def coverage(table, predicate):
        return {k for k, c in table.items() if predicate(c)}
    counts = {}
    for name, test in (("discovered", lambda c: c["witnesses"] > 0),
                       ("reliable", lambda c: c["witnesses"] >= 2)):
        now, before = coverage(cells, test), coverage(state["cells"], test)
        counts[name] = len(now)
        counts["new_" + name] = sorted(now - before)
    for name, event in (("first_mastered", "FIRST_MASTERY"), ("lost_mastered", "LOSS"),
                        ("reacquired_mastered", "REACQUIRED")):
        counts[name] = sorted(k for k, c in cells.items() if c["mastery_event"] == event)
    counts["mastered"] = sum(c["status"] == "MASTERED" for c in cells.values())
    # A return to the observed map after a gap is not by itself new progress.
    counts["new_mastered"] = sorted(counts["first_mastered"] + counts["reacquired_mastered"])
    for observation in ("NOT_RETESTED", "INSUFFICIENT", "NEVER_OBSERVED"):
        counts[observation.lower()] = sorted(k for k, c in cells.items() if c["observation"] == observation)
    counts["visited"] = sum(bool(c["teacher_n"]) for c in cells.values())
    counts["global_visited"] = sum(bool(c["global_n"]) for c in cells.values())
    counts["status_counts"] = {s: sum(c["status"] == s for c in cells.values()) for s in STATES}
    if stage == "fit":
        progress = counts["new_discovered"] or counts["new_reliable"] or counts["new_mastered"]
        new["stagnant"] = 0 if progress or generation == 0 else state["stagnant"] + 1
        # Only the hard budget is final at collection time. Admission can change
        # which student would be exploring next, invalidating a soft stop.
        new["stop"] = generation >= LIMIT
        counts["coverage_stalled"] = (not CENTER_ONLY and new["stagnant"] >= NO_GROWTH
                                      and counts["global_visited"] == len(cells))
    new.update(generation=generation, policy_hash=policy_hash, refreshed=stage == "refresh")
    new["history"].append(dict(stage=stage, generation=generation, policy_hash=policy_hash, n=len(records),
                               stagnant=new["stagnant"], stop=new["stop"], **counts))
    return new


def advance(state, generation, records, policy_hash):
    """Use the collector's identity, never attribute the evidence to its successor."""
    _require(generation == state["generation"] + 1 and not state["refreshed"] and not state["stop"]
             and (policy_hash is None if generation == 0 else bool(policy_hash)), "invalid generation or actor")
    if state["history"] and "selected" in state["history"][-1]:
        _require(policy_hash == state["history"][-1]["selected"], "collector differs from adopted policy")
    records = list(records)
    _require(bool(records), "empty fit panel")
    return _update(state, generation, records, policy_hash, "fit")


def after_admission(state, selected):
    """Resolve a soft stop once, without crediting fit observations to the new student."""
    last = state["history"][-1]
    _require(last["stage"] == "fit" and "selected" not in last and selected
             and last["generation"] == state["generation"] and last["policy_hash"] == state["policy_hash"],
             "invalid or repeated admission")
    changed = selected != state["policy_hash"]
    stagnant = 0 if changed else state["stagnant"]
    stop = state["generation"] >= LIMIT or (not changed and last["coverage_stalled"])
    entry = dict(last, selected=selected, stagnant_before_admission=state["stagnant"],
                 stagnant=stagnant, stop=stop)
    return dict(state, stagnant=stagnant, stop=stop, history=state["history"][:-1] + [entry])


def refresh(state, records, policy_hash):
    """Recompute mastery from new frozen-policy checks alone. Keep fit discovery fixed."""
    _require(not state["refreshed"] and bool(policy_hash), "invalid frozen policy")
    records = list(records)
    generation = records[0].get("generation", state["generation"]) if records else state["generation"]
    _require(generation >= state["generation"], "confirmation predates last collection")
    return _update(state, generation, records, policy_hash, "refresh")
