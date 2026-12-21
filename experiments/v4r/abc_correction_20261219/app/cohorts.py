"""Immutable stratified matched panels. Band annotations are not controller features."""

from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import dataclasses, csv
from target_rl.scenario import scenario
from .contract import CFG, P, check, content_hash, file_sha256, read, teacher_model
from . import paired_evidence as audit

BASE = Path(__file__).resolve().parents[1]
I = BASE / "inputs"
NAME = "V4R-L2-ABC-revision-1"
LOCKED = {
    "selection.csv": "de1671ea1e8e8da8242f207f8f81bf9e832a0e240b9e9d3872185115cf4ec125",
    "run_protocol.json": "bdf2f929d57de55d890f58038e69bde67efbed0c98ada324ca350b4016a99f19",
    "B1_inventory.csv": "9e7bbb967dc44410b71114684ee7e78cef8e2ac83da16b9b7d5906eb2947dcd9",
}
LOCKED.update(
    {
        "fresh.csv": "b384acac7214c24b2b46aea499b165e1166712f5b13e795c14a6df52803069f0",
        "revision.json": "e3d87dbd60bd21806209b736966139eebbb92da696181f5fece5882eb4a959ce",
        "legacy_dev.json": "4ec5b60887e7febcab25895c2ec79ea5a6a6d0466344549da207f1dab2152626",
        "legacy_train.json": "4d8ba028b2c887bebbfbb9e154c1f191b8508e9db7729e786b9040496dc91407",
    }
)


def input_identity():
    for n, h in LOCKED.items():
        check(file_sha256(I / n) == h, "changed task input " + n)
    files = [p for d in (BASE / "app", I) for p in d.iterdir() if p.is_file()]
    files.extend(
        BASE / n
        for n in (
            "launch.py",
            "ops/sample.py",
            "ops/freeze_mixed.py",
            "train_balanced.py",
            "checks/verify.py",
            "checks/check.py",
            "archive_r0.py",
            "fit_r0.py",
            "make_dual.py",
            "run_repair.py",
            "run_dual.py",
        )
    )
    return {p.relative_to(BASE).as_posix(): file_sha256(p) for p in sorted(files)}


@lru_cache(None)
def ledger():
    input_identity()
    groups = defaultdict(list)
    with (I / "selection.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            groups[r["panel"]].append(r)
    check(len(groups) == 32, "unknown panel")
    with (I / "fresh.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            groups[r["panel"]].append(r)
    check(len(groups) == 61, "unexpected schedule")
    return groups


def panel(role):
    rows = ledger()[role]
    n = {"fit": 300, "holdout": 100}.get(role, 400)
    start = {"fit": 37170000, "holdout": 37170300, "development": 37180000}.get(role)
    if role.startswith("fresh"):
        n = 300
        start = 38170000 + (int(role[5:]) - 1) * 300
    elif start is None:
        start = 37190000 + (int(role[4:]) - 2) * 400
    check(len(rows) == 2 * n, "row count")
    result = []
    for j, r in enumerate(rows):
        sid = start + j // 2
        slot = j % 2
        cid = f"abc17_{role}_{sid}_{slot}"
        check(
            int(r["scene"]) == sid and r["case_id"] == cid and int(r["slot"]) == slot,
            "row assignment",
        )
        if slot == 0:
            sc = dataclasses.asdict(scenario("L2", sid, CFG))
        result.append(
            dict(
                case_id=cid,
                target_id=cid,
                scenario_id=f"L2_{sid}",
                scenario=sc.copy(),
                target=dict(
                    name=cid, range_km=float(r["range_km"]), speed_mps=float(r["speed_mps"])
                ),
                split=role,
                stream=17,
                slot=slot,
                support_band=r["support_band"],
            )
        )
    for s in range(2):
        check(
            Counter(x["support_band"] for x in result[s::2])
            == dict(A=n // 2, B=n * 3 // 10, C=n // 5),
            "slot imbalance",
        )
    return result


def fit_block():
    held = panel("holdout")
    return panel("fit") + held, sorted({x["case_id"][:-2] for x in held})


def entry(role, rows):
    return dict(split=role, n=len(rows), cases_sha256=content_hash(rows))


def assemble(variant="guarded"):
    check(variant in ("anchored", "fresh", "guarded"), "unregistered design")
    run = read(I / "revision.json")
    check(
        variant in run["variants"] and run["seed"] == 17 and run["allow_test"] is False, "protocol"
    )
    t, held = fit_block()
    train = [t]
    if variant == "fresh":
        train.extend(panel(f"fresh{j:02d}") for j in range(1, 30))
    dev = panel("development")
    gate = [panel(f"gate{j:02d}") for j in range(2, 31)]
    manifest = dict(
        name=NAME,
        fit_seed=17,
        variant=variant,
        rounds=30,
        test_access=False,
        binding=input_identity(),
        holdout_sha256=content_hash(held),
        train=[entry("initial" if i == 0 else "fit", v) for i, v in enumerate(train)],
        dev=entry("development", dev),
        gate=[entry("admission", g) for g in gate],
        fit_sha256=content_hash(t[:600]),
        reserved_sha256=content_hash(t[600:]),
        plan=run,
    )
    return dict(manifest=manifest, train=train, holdout=held, dev=dev, gate=gate)


def check_disjoint(designs):
    check(len(designs) == 1, "one seed per deployment")
    d = designs[0]
    variant = d["manifest"]["variant"]
    if variant == "balanced":
        from .balanced import validate
        from . import l2_panels
        if d['manifest']['name']==l2_panels.NAME:
            validate=l2_panels.validate

        validate(d)
        return
    # Reconstruct from pinned inputs. Includes comparisons of all case values,
    # not just IDs or a caller-supplied hash.
    check(d == assemble(variant), "changed cohort, split, scenario or binding")
    check(P["maximum_generations"] == 30 and len(d["holdout"]) == 100, "unexpected training budget")
    seen = set()
    targets = set()
    keys = set()
    blocked = {int(k.rsplit("_", 2)[1]) for k in teacher_model()["fit_cases"]}
    for block in [*d["train"], d["dev"], *d["gate"]]:
        audit.validate_manifest(block, ["check"])
        for x, y in zip(block[::2], block[1::2], strict=True):
            sid = x["scenario"]["seed"]
            check(
                sid not in seen
                and sid not in blocked
                and x["scenario_id"] == y["scenario_id"]
                and x["scenario"] == y["scenario"]
                and [x["slot"], y["slot"]] == [0, 1],
                "scene overlap or split pair",
            )
            seen.add(sid)
            for t in (x, y):
                k = t["case_id"]
                point = (t["target"]["range_km"], t["target"]["speed_mps"])
                check(
                    k not in keys
                    and k == t["target_id"] == t["target"]["name"]
                    and point not in targets
                    and 1500 <= point[0] <= 2700
                    and 1050 <= point[1] <= 1850,
                    "coordinate or ID reuse",
                )
                keys.add(k)
                targets.add(point)
    n = 21100 if variant == "fresh" else 12400
    check(len(seen) == n and len(keys) == len(targets) == 2 * n, "ledger")


def build(variant="anchored"):
    d = assemble(variant)
    check_disjoint([d])
    return d
