"""Pinned seed-17 training export. The retrospective groups never select pilot cases.

Only the two training arms, morph label counts and metadata are loaded. The
export bundles some development summaries in meta.json.gz: drop those fields
at the boundary. No development or test result file is opened.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path


_COMMIT = "c00645aaee7a3bb51bcc41a42d0d390f08fea94f"
_EXPERIMENT = "cb790231a8de8562a2789f160c1730aa2dbb8336de6c33be8a8dffb7ccbda28c"
_TRAIN = "4d8ba028b2c887bebbfbb9e154c1f191b8508e9db7729e786b9040496dc91407"
_MANIFESTS = {
    "cohorts": "3f9dba19bbca8c346518053c7df2175b3e3d3e5cb24401152398908419c38664",
    "statuses": "5df279501cf12d6391b04bd3415ba1e89338a947bba09244bbc6ea74ffa764a7",
}
_HIT, _MISS = "COMPLETED_HIT", "COMPLETED_MISS"
_REJECTED = "CERTIFICATION_REJECTED"
_FAILURES = {_REJECTED, "PHYSICAL_CONSTRAINT_VIOLATION", "AERODYNAMIC_MODEL_DOMAIN_EXIT"}
_CHANGE, _HOLD = "ACCEPTED_IMPROVEMENT", "FEASIBLE_HOLD"
_PILOT_GROUPS = ("missing", "near", "far", "control_success")
_R = range(10)
_TRAIN_FILES = {"meta"} | {f"{stem}_{i:02d}" for stem in ("labels", "morph_round", "fixed_round") for i in _R}
_TABLES = tuple[dict[str, list], ...]


@dataclass(frozen=True)
class Archive:
    meta: dict
    key: dict[str, str]
    fold: dict[str, str]
    lab: _TABLES
    m: _TABLES
    f: _TABLES


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(blob):
    return hashlib.sha256(blob).hexdigest()


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _read_files(root):
    # Use a positive list. Manifest paths are never used to construct filenames.
    expected = {}
    for stem, digest in _MANIFESTS.items():
        raw = (root / (stem + ".sha256")).read_bytes()
        _check(_sha(raw) == digest, f"wrong {stem} manifest SHA-256")
        for line in raw.decode("ascii").splitlines():
            h, name = line.split("  ")
            _check(name not in expected, f"duplicate manifest member {name}")
            expected[name] = h

    def read(name):
        _check(name in _TRAIN_FILES, "training export members only")
        rel = f"data/{name}.json.gz"
        blob = (root / rel).read_bytes()
        _check(_sha(blob) == expected.get(rel), f"wrong SHA-256 for {rel}")
        return json.loads(gzip.decompress(blob))

    meta = read("meta")
    meta["cohorts"] = {"train": meta["cohorts"]["train"]}
    meta["batches"] = [b for b in meta["batches"] if b["split"] == "train"]
    meta.pop("stops", None)
    for model in meta["models"]:
        if model[3] is not None:
            model[3] = {k: v for k, v in model[3].items() if not k.startswith(("development_", "dev_"))}
    return meta, read


def _members(meta):
    _check(meta["commit"] == _COMMIT and meta["experiment"] == _EXPERIMENT, "wrong experiment")
    train_hash, cases = meta["cohorts"]["train"]
    _check(train_hash == _TRAIN and len(cases) == 800, "wrong training cohort")
    key = {}
    pairs = defaultdict(set)
    for case, sid, x, y in cases:
        pair, level = case.rsplit("_", 1)
        _check(case not in key and _number(x) and _number(y), "duplicate or invalid case")
        _check(pair.startswith("ld_") and sid == "L2_" + pair[3:], "scenario mismatch")
        key[case] = sid
        pairs[pair].add(level)
    _check(len(pairs) == 400 and all(s == {"F", "M"} for s in pairs.values()), "unpaired cohort")
    held = meta["models"][0][-1]["holdout_scenarios"]
    _check(len(set(held)) == len(held) == 100 and set(held) < pairs.keys(), "wrong holdout")
    for model in meta["models"]:
        _check(model[-1]["holdout_scenarios"] == held, "holdout drift")
    return key, {case: "holdout" if case[:-2] in held else "fit" for case in key}


def _index(rows, key, width, name):
    table = {}
    for row in rows:
        _check(len(row) == width and row[0] in key and row[0] not in table, f"invalid or duplicate {name}")
        table[row[0]] = row
    _check(table.keys() == key.keys(), f"missing {name}")
    return table


def _severity(row):
    return max(abs(row[3]) / 5.0, abs(row[4]) / 25.0)


def _validate_result(row, arm):
    case, status, g, dx, dy, cost, switches, end, margin = row
    _check(all(map(_number, row[2:])) and 0 < end <= 1200 and cost >= 0, f"invalid result {case}")
    _check(type(switches) is int and switches >= 0 and (arm == "morph" or switches == 0),
           f"wrong switch count {case}")
    if status in (_HIT, _MISS):
        _check(end == 1200 and (status == _HIT) == (_severity(row) <= 1), f"inconsistent hit {case}")
        distance = math.hypot(dx / 5, dy / 25)
        expected = 1.0 if status == _HIT else -min(0.5 * math.log2(max(distance, 1)), 3)
    else:
        _check(status in _FAILURES, f"unknown status {case}")
        expected = -4.0
    _check(math.isclose(g, expected, abs_tol=1e-9), f"inconsistent return {case}")


def _validate_label(row):
    case, total, eligible, initial, failed, clipped, rejected, *flags, counts, reasons = row
    numbers = [total, eligible, failed, clipped, rejected, *counts.values(), *reasons.values()]
    _check(all(type(n) is int and n >= 0 for n in numbers) and 1 <= total <= 25,
           f"invalid label count {case}")
    _check(initial in (_CHANGE, _HOLD) and all(x is True for x in flags), f"initial label mismatch {case}")
    _check(set(counts) <= {_CHANGE, _HOLD, "FAILED_HOLD", "CLIPPED_TARGET_REJECTED"}
           and sum(counts.values()) == total - 1
           and eligible == counts.get(_CHANGE, 0) + counts.get(_HOLD, 0)
           and failed == counts.get("FAILED_HOLD", 0) == sum(reasons.values())
           and rejected == counts.get("CLIPPED_TARGET_REJECTED", 0) <= clipped < total,
           f"inconsistent correction labels {case}")


def _validate_lineage(a):
    batches = {(b["arm"], b["index"]): b for b in a.meta["batches"]}
    expected = {(arm, i) for arm in ("morph", "fixed") for i in _R}
    _check(len(a.meta["batches"]) == len(a.meta["models"]) == 20 and batches.keys() == expected,
           "incomplete training manifest")
    for arm, gen, file_hash, collection, model in a.meta["models"]:
        i = gen - 1
        _check((arm, i) in expected, "duplicate or invalid generation")
        expected.remove((arm, i))
        batch = batches[arm, i]
        _check(batch["n"] == 800 and not batch["missing"] and model["n_flights"] == gen * 800,
               "wrong generation denominator")
        # The export contains R9, but no finalized v10 evaluation.
        if collection is not None:
            results = (a.m if arm == "morph" else a.f)[i]
            _check(collection["seed"] == 17 and collection["experiment"] == _EXPERIMENT
                   and collection["morph"] is (arm == "morph")
                   and collection["generation"] == gen and collection["round"] == f"R{i}"
                   and collection["collection_actor"] == ("student" if i else "teacher")
                   and collection["file_sha256"] == file_hash and collection["model_sha256"] == model["sha256"]
                   and collection["collection_sha256"] == batch["source"]["index"]
                   and collection["collection_categories"] == Counter(r[1] for r in results.values()),
                   f"collection mismatch {arm} R{i}")
        else:
            _check(gen == 10, "missing collector")
        if arm == "morph":
            for fold, field in (("fit", "train"), ("holdout", "holdout")):
                n = sum(r[2] for tab in a.lab[:gen] for case, r in tab.items() if a.fold[case] == fold)
                _check(model["label_training"][field + "_correction_labels"] == n,
                       f"correction ledger mismatch v{gen} {fold}")


def load_archive(root: Path) -> Archive:
    meta, read = _read_files(Path(root))
    key, fold = _members(meta)

    def tables(name, width):
        return tuple(_index(read(f"{name}_{i:02d}"), key, width, f"{name} R{i}") for i in _R)

    a = Archive(meta, key, fold, tables("labels", 12), tables("morph_round", 9), tables("fixed_round", 9))
    for i in _R:
        for case in key:
            _validate_result(a.m[i][case], "morph")
            _validate_result(a.f[i][case], "fixed")
            _validate_label(a.lab[i][case])
    _validate_lineage(a)
    return a


def _hits(results):
    return sum(row[1] == _HIT for row in results)


def _early_group(first_three, available):
    """Classification at R3, deliberately blind to R0 and all subsequent visits."""
    n = _hits(first_three)
    if n:
        return "control_success" if n == 3 else "mixed"
    if not all(available):
        return "missing"
    z = [_severity(r) for r in first_three if r[1] == _MISS]
    if not z:
        return "no_complete"
    return "near" if min(z) <= 2 else "far"


def _early(a, case):
    return _early_group([a.m[i][case] for i in (1, 2, 3)], [a.lab[i][case][2] for i in (1, 2, 3)])


def select_pilot(a: Archive) -> dict:
    """Fixed 32-scenario audit panel. Hash order and scarcity priority are predeclared."""
    pools = {g: [] for g in (*_PILOT_GROUPS, "no_complete", "mixed")}
    for case, sid in a.key.items():
        if a.fold[case] != "fit":
            continue
        group = _early(a, case)
        rank = _sha(f"v4r-outcome-panel/1|17|{group}|{case}".encode("ascii"))
        pools[group].append(dict(case=case, scenario=sid, stratum=case[-1], fold="fit", group=group, rank=rank))
    selected, used = [], set()
    for group in _PILOT_GROUPS:
        n = 0
        for r in sorted(pools[group], key=lambda x: (x["rank"], x["case"])):
            if r["scenario"] in used:
                continue
            selected.append(r)
            used.add(r["scenario"])
            n += 1
            if n == 8:
                break
        _check(n == 8, f"insufficient distinct fit scenarios for {group}")

    def stats(rows):
        return dict(cases=len(rows), scenarios=len({r["scenario"] for r in rows}),
                    strata=dict(Counter(r["stratum"] for r in rows)))

    panel = dict(schema="v4r-outcome-panel/1", seed=17, source=_EXPERIMENT, rounds=[1, 2, 3],
                 priority=list(_PILOT_GROUPS), per_group=8, pools={k: stats(v) for k, v in pools.items()},
                 rows=selected)
    panel["sha256"] = _sha(json.dumps(panel, sort_keys=True, separators=(",", ":")).encode("ascii"))
    return panel


def _describe(a, case):
    visits = [table[case] for table in a.m[1:]]
    labels = [table[case] for table in a.lab[1:]]
    teacher = a.m[0][case][1]
    fixed_hits = _hits([table[case] for table in a.f])
    normal = [r for r in visits if r[1] in (_HIT, _MISS)]
    z = min(map(_severity, normal), default=None)
    n = _hits(visits)
    uncovered = sum(not row[2] for row in labels)
    early = _early(a, case)
    hard = not n and not uncovered
    segment = None
    if hard:
        if teacher == _HIT or fixed_hits:
            segment = "other_hit"
        elif z is None:
            segment = "incomplete"
        else:
            segment = "near" if z <= 2 else "far"
    changed = [r[10].get(_CHANGE, 0) for r in labels]
    eligible = sum(r[2] for r in labels)
    return dict(
        case=case, scenario=a.key[case], stratum=case[-1], fold=a.fold[case],
        group117=teacher == _REJECTED and not a.lab[0][case][2],
        group128=hard, early138=early in ("near", "far", "no_complete"),
        early_group=early, segment=segment, history_hits=n, later_hits=_hits(visits[3:]),
        teacher_outcome=teacher, teacher_hit=teacher == _HIT, fixed_any=bool(fixed_hits),
        normal=len(normal), best_normal_ratio=z, uncovered=uncovered,
        raw=sum(r[1] - 1 for r in labels), eligible=eligible, changed=sum(changed),
        unchanged=eligible - sum(changed), n_changed_visits=sum(v > 0 for v in changed),
    )


def diagnose(a: Archive) -> dict:
    """R1..R9 correction coverage and outcomes, with R0 counted separately."""
    rows = [_describe(a, case) for case in sorted(a.key)]
    groups = {k: [r for r in rows if r[k]] for k in ("group117", "group128", "early138")}
    old, hard, early = (groups[k] for k in ("group117", "group128", "early138"))
    totals = ("raw", "eligible", "changed", "unchanged", "normal")
    summary = dict(
        experiment=a.meta["experiment"], commit=a.meta["commit"], cases=len(rows),
        scenarios=len(set(a.key.values())), rounds=list(range(1, 10)),
        **{k: len(v) for k, v in groups.items()},
        overlap=sum(r["group117"] for r in hard),
        group117_later_successes=sum(r["history_hits"] > 0 for r in old),
        group128_segments=dict(Counter(r["segment"] for r in hard)),
        group128_teacher=dict(Counter(r["teacher_outcome"] for r in hard)),
        group128_totals={k: sum(r[k] for r in hard) for k in totals},
        group128_changed_all_rounds=sum(r["n_changed_visits"] == 9 for r in hard),
        early_followup=dict(hits=sum(r["later_hits"] for r in early), visits=6 * len(early),
                            cases_with_hits=sum(r["later_hits"] > 0 for r in early)),
        groups={k: dict(scenarios=len({r["scenario"] for r in v}),
                        folds=dict(Counter(r["fold"] for r in v)),
                        strata=dict(Counter(r["stratum"] for r in v))) for k, v in groups.items()},
    )
    return {"rows": rows, "summary": summary}
