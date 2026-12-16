"""Blind paired-cells schedules for repeated, fresh and crossed DAgger visits.

R0 and development are the existing designs. Each later fresh round replaces
only the 300 fit pairs. Admission uses an independent 400-pair block per
comparison, common to both arms and all fit seeds. No test generator here.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict

import numpy as np

from target_rl.plan_identity import content_hash
from target_rl.scenario import scenario
from target_rl.v4r import paired_design as cells
from target_rl.v4r import paired_evidence as audit
from target_rl.v4r.contracts import STRATA

NAME = "paired-admission-cells-v1"
CROSSED_NAME = "paired-admission-crossed-v1"
SEEDS = tuple(sorted(cells.TRAIN))
FRESH_START = 1_000_000
GATE_START = 1_100_000
DIAGNOSTIC_START = 1_150_000
RESERVED_TEST = (1_200_000, 1_200_399)
MAX_ROUNDS = 30


def _check_ranges(cfg):
    reserved = [
        *cells.TRAIN.values(),
        cells.DEV,
        (FRESH_START, FRESH_START + 10_000 * len(SEEDS) - 1),
        (GATE_START, GATE_START + 400 * (MAX_ROUNDS - 1) - 1),
        (DIAGNOSTIC_START, DIAGNOSTIC_START + 399),
        RESERVED_TEST,
    ]
    configured = list(cfg["v4r"]["splits"].values()) + [
        bounds for k, bounds in cfg.get("seeds", {}).items() if k != "training_runs"
    ]
    for i, (lo, hi) in enumerate(reserved):
        if any(lo <= end and start <= hi for start, end in reserved[:i] + configured):
            raise ValueError("admission namespace overlaps another split")


def _pairs(cfg, start, size):
    # Use a prefix of the original round-robin cell draw. The block address is
    # independent of the number of rounds, queue order, arm and policy outcomes.
    coords = cells._draw(cfg, start)
    level = cfg["disturbance"]["main_level"]
    out = []
    for j in range(size):
        seed = start + j
        sc = asdict(scenario(level, seed, cfg))
        for label in ("F", "M"):
            name = f"{NAME}_{seed}_{label}"
            d, v = coords[label][j]
            out.append(
                dict(
                    case_id=f"ld_{seed}_{label}",
                    scenario_id=f"{level}_{seed}",
                    scenario=sc.copy(),
                    stratum=STRATA[label],
                    target_id=name,
                    target=dict(name=name, range_km=d, speed_mps=v),
                )
            )
    return out


def _held_prefixes(cases, seed):
    groups = np.unique([c["case_id"].rsplit("_", 1)[0] for c in cases])
    if len(groups) != 400:
        raise ValueError("expected 400 R0 scenario groups")
    return sorted(np.random.default_rng(seed).choice(groups, 100, replace=False).tolist())


def _describe(cfg, cases, split, start, size):
    return dict(
        name=NAME,
        split=split,
        fresh_seed_range=[start, start + size - 1],
        cases_sha256=content_hash(cases),
        coverage=cells.coverage(cases, cfg),
    )


def diagnostic(cfg):
    """A separate blind panel for diagnostics; never reused by an admission decision."""
    _check_ranges(cfg)
    cases = _pairs(cfg, DIAGNOSTIC_START, 400)
    audit.validate_manifest(cases, ["diagnostic"])
    cells.coverage(cases, cfg)
    return cases


def _train_start(seed, index):
    return FRESH_START + SEEDS.index(seed) * 10_000 + index * 300


def _cross_groups(cases, start):
    """Pair all 300 fresh fit scenarios, maximizing opposite-sign dv pairs.

    Zero belongs to the nonnegative stratum. Shuffle the completed pairs as
    well, so unmatched same-sign pairs do not always get the last targets.
    """
    scenarios = {c["scenario"]["seed"]: c["scenario"] for c in cases}
    if len(cases) != 600 or set(scenarios) != set(range(start, start + 300)):
        raise ValueError("crossing requires the 300 fresh training scenarios")
    rng = np.random.default_rng([20261216, start])
    negative, nonnegative = [], []
    for seed in sorted(scenarios):
        dv = scenarios[seed]["dv"]
        if not audit.number(dv):
            raise ValueError("invalid initial offset")
        (negative if dv < 0 else nonnegative).append(seed)
    rng.shuffle(negative)
    rng.shuffle(nonnegative)
    count = min(len(negative), len(nonnegative))
    surplus = negative[count:] + nonnegative[count:]
    pairs = list(zip(negative[:count], nonnegative[:count], strict=True))
    pairs.extend(zip(surplus[::2], surplus[1::2], strict=True))
    rng.shuffle(pairs)
    groups = {seed: i for i, pair in enumerate(pairs) for seed in pair}
    info = dict(
        rule="max-negative-vs-nonnegative-v1",
        seed=[20261216, start],
        groups=len(pairs),
        opposite_sign=count,
        same_sign=len(pairs) - count,
        pairs_sha256=content_hash(pairs),
    )
    return groups, info


def _cross_fields(c, start, index):
    group = f"{CROSSED_NAME}_{start}_{index:03d}"
    target = c["target"]
    return dict(
        cross_group_id=group,
        target_id=f"{group}_{c['case_id'][-1]}",
        target_sha256=content_hash([target["range_km"], target["speed_mps"]]),
        scenario_sha256=content_hash(c["scenario"]),
    )


def _cross_fit(cases, start):
    """Assign the first 150 round-robin F/M draws to 150 pairs, without redrawing."""
    groups, info = _cross_groups(cases, start)
    pool = [c["target"] for c in cases[:300]]
    for c in cases:
        index = groups[c["scenario"]["seed"]]
        c["target"] = pool[2 * index + ("F", "M").index(c["case_id"][-1])].copy()
        c.update(_cross_fields(c, start, index))
        c["target"]["name"] = c["target_id"]
    return info


def _check_crossing(cases, start, binding):
    """Only within a registered fit pair may one physical target occur twice."""
    groups, info = _cross_groups(cases, start)
    if binding.get("crossing") != info:
        raise ValueError("crossing identity mismatch")
    targets = {}
    for c in cases:
        fields = _cross_fields(c, start, groups[c["scenario"]["seed"]])
        if any(c.get(k) != v for k, v in fields.items()):
            raise ValueError("crossed case identity mismatch")
        other = targets.setdefault(c["target_id"], c)
        if other["target"] != c["target"]:
            raise ValueError("crossed partners must share a target")
    # validate_manifest already requires one F and one M per distinct scenario.
    if len(targets) != 300:
        raise ValueError("expected 150 crossed groups of two targets each")
    return targets.values()


def build(cfg, seed: int, rounds: int, *, crossed=False) -> dict:
    """Construct a prefix-stable plan. Repeat uses train[0] for every visit."""
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("unknown fitting seed")
    if type(rounds) is not int or not 1 <= rounds <= MAX_ROUNDS:
        raise ValueError("round count must be an integer from 1 to 30")
    if type(crossed) is not bool:
        raise ValueError("crossed must be a boolean")
    _check_ranges(cfg)
    initial, train_id = cells.design(cfg, cells.TRAIN[seed], "collect")
    dev, dev_id = cells.design(cfg, cells.DEV, "evaluate")
    holdout = _held_prefixes(initial, seed)
    held = set(holdout)
    train, gate = [initial], []
    manifest = dict(
        name=CROSSED_NAME if crossed else NAME,
        fit_seed=seed,
        rounds=rounds,
        train=[train_id],
        gate=[],
        dev=dev_id,
        holdout_sha256=content_hash(holdout),
        cell_width_km_mps=cells.CELL,
        proposals=cells.PROPOSALS,
        reserved_test_range=list(RESERVED_TEST),
        test_access=False,
    )
    for i in range(rounds - 1):
        start = _train_start(seed, i)
        fit = _pairs(cfg, start, 300)
        if crossed:
            crossing = _cross_fit(fit, start)
        fresh = iter(fit)
        block = [deepcopy(c) if c["case_id"].rsplit("_", 1)[0] in held else next(fresh) for c in initial]
        train.append(block)
        binding = _describe(cfg, block, "train", start, 300)
        if crossed:
            binding.update(name=CROSSED_NAME, crossing=crossing)
        manifest["train"].append(binding)
        start = GATE_START + i * 400
        gate.append(_pairs(cfg, start, 400))
        manifest["gate"].append(_describe(cfg, gate[-1], "gate", start, 400))
    design = dict(train=train, holdout=holdout, dev=dev, gate=gate, manifest=manifest)
    check_disjoint([design])
    return design


def check_disjoint(designs, diagnostic_cases=None):
    """Verify cohort hashes and namespaces across fit seeds. Never drop collisions."""
    used_points, fitted, shared = set(), set(), {}

    def verify(block, role, start, *, binding=None, common=False, held=None, crossed=False):
        audit.validate_manifest(block, [role])
        if len(block) != 800:
            raise ValueError(f"{role} needs exactly 400 scenarios")
        if binding is not None:
            digest = content_hash(block)
            if digest != binding["cases_sha256"]:
                raise ValueError(f"{role} digest mismatch")
            if common and start in shared:
                if shared[start] != digest:
                    raise ValueError("shared evaluation batch changed across seeds")
                return
            if common:
                shared[start] = digest
        # Enforcing each exact seed set implies disjointness between namespaces.
        held = held or {}
        actual, new_cases = set(), []
        for c in block:
            cid = c["case_id"]
            if cid in held:
                if c != held[cid]:
                    raise ValueError("held scenario or its targets changed")
                continue
            seed = c["scenario"]["seed"]
            if cid != f"ld_{seed}_{cid[-1]}":
                raise ValueError("inconsistent case and scenario")
            actual.add(seed)
            new_cases.append(c)
        if actual != set(range(start, start + (300 if held else 400))):
            raise ValueError(f"{role} scenario overlap or unexpected seeds")
        if held and binding["name"] != (CROSSED_NAME if crossed else NAME):
            raise ValueError("training variant mismatch")
        targets = _check_crossing(new_cases, start, binding) if crossed else new_cases
        for c in targets:
            point = (c["target"]["range_km"], c["target"]["speed_mps"])
            if point in used_points:
                raise ValueError("duplicate target coordinates")
            used_points.add(point)

    if diagnostic_cases is not None:
        verify(diagnostic_cases, "diagnostic", DIAGNOSTIC_START)
    for d in designs:
        m = d["manifest"]
        seed, n = m["fit_seed"], m["rounds"]
        if m.get("name") not in (NAME, CROSSED_NAME):
            raise ValueError("unknown paired design")
        if type(seed) is not int or seed in fitted or seed not in SEEDS:
            raise ValueError("duplicate or unknown fit seed")
        fitted.add(seed)
        if not (
            type(n) is int
            and 1 <= n <= MAX_ROUNDS
            and len(d["train"]) == len(m["train"]) == n
            and len(d["gate"]) == len(m["gate"]) == n - 1
        ):
            raise ValueError("incomplete paired design")
        if m["test_access"] is not False or m["reserved_test_range"] != list(RESERVED_TEST):
            raise ValueError("test reservation changed")
        verify(d["dev"], "development", cells.DEV[0], binding=m["dev"], common=True)
        for i, batch in enumerate(d["gate"]):
            verify(batch, "gate", GATE_START + i * 400, binding=m["gate"][i], common=True)
        r0 = d["train"][0]
        verify(r0, "train", cells.TRAIN[seed][0], binding=m["train"][0])
        if d["holdout"] != _held_prefixes(r0, seed) or content_hash(d["holdout"]) != m["holdout_sha256"]:
            raise ValueError("internal holdout changed")
        prefixes = set(d["holdout"])
        held = {c["case_id"]: c for c in r0 if c["case_id"].rsplit("_", 1)[0] in prefixes}
        for i, batch in enumerate(d["train"][1:]):
            verify(
                batch, "train", _train_start(seed, i), binding=m["train"][i + 1],
                held=held, crossed=m["name"] == CROSSED_NAME,
            )
    if not fitted:
        raise ValueError("no designs to check")
