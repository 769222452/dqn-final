"""Two distinct roles: collect with the newest student; deploy only an admitted student."""

import csv
from collections import Counter, defaultdict
from dataclasses import asdict
import numpy as np
from target_rl.scenario import scenario
from target_rl.v4r.contracts import region, _inside_batch
from . import cohorts, paired_evidence as audit
from .contract import CFG, P, check, content_hash, file_sha256, read, teacher_model

NAME = "V4R-L2-mixed-collector-1"
MIXED = "c8ba5ce38daf2b47f9cf4bcfdcea3746ae16f72bf827d1be1a4b60932dffa499"
SOURCE = "dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd"
VARIANT = "balanced"


def make(role, seed, slot, band, km, mps, original=None):
    cid = f"mix17_{role}_{seed}_{slot}"
    sc = asdict(scenario("L2", seed, CFG))
    case = dict(
        case_id=cid,
        target_id=cid,
        scenario_id=f"L2_{seed}",
        scenario=sc,
        target=dict(name=cid, range_km=km, speed_mps=mps),
        split=role,
        stream=17,
        slot=slot,
        support_band=band,
    )
    if original is not None:
        check(
            original["scenario"] == sc
            and original["scenario_id"] == case["scenario_id"]
            and original["case_id"] == f"ld_{seed}_{band}",
            "legacy assignment drift",
        )
        case["original_case_id"] = original["case_id"]
        case["original_target_id"] = original["target_id"]
    return case


def assemble(smoke=False):
    check(type(smoke) is bool, "invalid run profile")
    prefix = "smoke_" if smoke else ""
    path = cohorts.I / "mixed.csv"
    check(file_sha256(path) == MIXED, "mixed draw changed")
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as f:
        for z in csv.DictReader(f):
            role = z["role"]
            if role.startswith("smoke_") != smoke:
                continue
            groups[role].append(
                make(role, int(z["seed"]), int(z["slot"]), z["band"], float(z["D"]), float(z["V"]))
            )
    if not smoke:
        for j, raw in enumerate(read(cohorts.I / "legacy_dev.json")):
            t = raw["target"]
            groups["development"].append(
                make(
                    "development",
                    140000 + j // 2,
                    j % 2,
                    "FM"[j % 2],
                    t["range_km"],
                    t["speed_mps"],
                    raw,
                )
            )
    nr = 3 if smoke else P["maximum_generations"]
    fit = groups.pop(prefix + "fit")
    hold = groups.pop(prefix + "holdout")
    dev = groups.pop(prefix + "development")
    gates = [groups.pop(prefix + f"gate{n:02d}") for n in range(2, nr + 1)]
    check(not groups, "extra panel")
    train = fit + hold
    held = sorted({z["case_id"][:-2] for z in hold})
    run = dict(
        source=SOURCE,
        profile="smoke" if smoke else "full",
        seed=17,
        roles=["morph"],
        initialization="random",
        reference_use="development_only_after_run",
        collect="last_fitted_student",
        admit="fresh_matched_parent_vs_candidate",
        fitted_cases=len(fit),
        held_scenes=len(held),
        development="disjoint_smoke" if smoke else "legacy_140000_140399",
        fit_strategy="R0 teacher, then student visits; aggregate distinct eligible corrections; one initial label per case",
        draw_sha256=MIXED,
        formal_test=False,
    )
    manifest = dict(
        name=NAME,
        variant=VARIANT,
        fit_seed=17,
        rounds=nr,
        test_access=False,
        binding=cohorts.input_identity(),
        holdout_sha256=content_hash(held),
        train=[cohorts.entry("initial", train)],
        dev=cohorts.entry("development", dev),
        gate=[cohorts.entry("admission", g) for g in gates],
        fit_sha256=content_hash(fit),
        reserved_sha256=content_hash(hold),
        plan=run,
    )
    return dict(manifest=manifest, train=[train], holdout=held, dev=dev, gate=gates)


def validate(d):
    smoke = d["manifest"]["plan"]["profile"] == "smoke"
    check(d == assemble(smoke), "changed balanced cohort or configuration")
    a = 6 if smoke else 600
    t = d["train"][0]
    blocks = [t[:a], t[a:], d["dev"], *d["gate"]]
    want = (
        [dict(M=3, A=1, B=1, C=1), dict(M=1, A=1), dict(F=2, M=2)] + [dict(M=2, A=1, B=1)] * 2
        if smoke
        else [dict(M=300, A=150, B=90, C=60), dict(M=100, A=50, B=30, C=20), dict(M=400, F=400)]
        + [dict(M=400, A=200, B=120, C=80)] * 29
    )
    seen = set()
    points = set()
    blocked = {int(x.rsplit("_", 2)[1]) for x in teacher_model()["fit_cases"]}
    for lo, hi in [*CFG["v4r"]["splits"].values(), P["test_scenario_range"]]:
        blocked.update(range(lo, hi + 1))
    for panel, counts in zip(blocks, want, strict=True):
        audit.validate_manifest(panel, ["check"])
        check(Counter(z["support_band"] for z in panel) == counts, "bad strata")
        for x, y in zip(panel[::2], panel[1::2], strict=True):
            sid = x["scenario"]["seed"]
            check(
                x["scenario"] == y["scenario"]
                and [x["slot"], y["slot"]] == [0, 1]
                and sid not in seen
                and sid not in blocked,
                "mixed scenario overlap",
            )
            seen.add(sid)
            for case in (x, y):
                target = case["target"]
                p = (target["range_km"], target["speed_mps"])
                check(
                    p not in points and 1500 <= p[0] <= 2700 and 1050 <= p[1] <= 1850,
                    "duplicate or invalid target",
                )
                points.add(p)
    rows = [q for b in blocks for q in b]
    xy = np.array([(q["target"]["range_km"], q["target"]["speed_mps"]) for q in rows])
    geom = region(CFG)
    fixed = _inside_batch(geom["fixed_hull"], xy)
    m = _inside_batch(geom["morph_hull"], xy) & ~fixed
    check(np.array_equal(m, [q["support_band"] == "M" for q in rows]), "M coverage mismatch")
    check(
        all(inside for inside, q in zip(fixed, rows) if q["support_band"] == "F"),
        "F coverage mismatch",
    )
    from ops.freeze_mixed import band, support_table

    bins = support_table()
    check(
        all(
            band(*xy[i], bins) == q["support_band"]
            for i, q in enumerate(rows)
            if q["support_band"] in "ABC"
        ),
        "B1 support mismatch",
    )
    check(
        len(seen) == (10 if smoke else 12400) and len(points) == 2 * len(seen), "wrong denominator"
    )
    return d


def scores(rows, cases):
    check(
        len(rows) == len(cases) > 0
        and [x["case_id"] for x in rows] == [x["case_id"] for x in cases],
        "incomplete strata",
    )
    groups = defaultdict(list)
    for row, case in zip(rows, cases, strict=True):
        groups[case["support_band"]].append(row)
    return dict(
        n=len(rows),
        hits=sum(r["hit"] for r in rows),
        bands={
            k: dict(
                n=len(g),
                hits=sum(r["hit"] for r in g),
                mean_G=sum(r["G"] for r in g) / len(g),
                categories=dict(Counter(r["failure_category"] for r in g)),
            )
            for k, g in groups.items()
        },
    )


def collection(n, previous, accepted, variant):
    """At R0 only the teacher flies. Subsequently the newest fitted student collects in balanced mode."""
    if variant != VARIANT:
        return accepted
    check(set(accepted) <= set(previous), "missing latest student")
    models = {arm: previous[arm] for arm in accepted}
    for arm, m in models.items():
        check(
            (m is None) == (n == 1) and (m is None or len(m["fit_identity"]["plan_data"]) == n - 1),
            "stale collection student",
        )
    return models


def diagnostics(rows, cases, nfit):
    return dict(
        collection_fit=scores(rows[:nfit], cases[:nfit]),
        collection_holdout=scores(rows[nfit:], cases[nfit:]),
    )
