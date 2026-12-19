"""Disjoint, evaluation-only replay of four archived policies and two crossed policies."""

from __future__ import annotations

import csv
import os
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.v4r.paired_admission_20261216.actors import Student
from target_rl.plan_identity import _store_initialization_lock, content_hash, file_sha256
from target_rl.scenario import scenario
from target_rl.v4r import policy_control as pc

from . import cohorts, paired_evidence as audit
from .admission import _index
from .batches import check_stop, save
from .contract import CFG, NET, Q, RULES, check, encode, identity, read, runtime, teacher_model

INPUTS = Path(__file__).resolve().parents[1] / "inputs"
MODELS = {
    "abc1": "601bf39e8955deeb8a965c303c883f1fb4ce8268c284be8f07030e6dc386a81c",
    "abc3": "d330300b45e2185d2558482382657c66a8ec52c07dd84fc8be4147b6a2394051",
    "legacy1": "0a830c206fb1944c7e9182e73079df916d7cf1084f94591a110ffdf834f6cec2",
    "legacy8": "d3f77fc00ae8c1613e7de36d4d6f068b9c31380072c14b1e4203695a4deff040",
}
EXPERIMENTS = {
    "abc": "1c6673b7d06a20d34edd6790d41bf9226a39b5d7bd44183e5dfd914e5c5bc8d3",
    "legacy": "cb790231a8de8562a2789f160c1730aa2dbb8336de6c33be8a8dffb7ccbda28c",
}
INPUT_SHA = {
    "legacy_train.json": "4d8ba028b2c887bebbfbb9e154c1f191b8508e9db7729e786b9040496dc91407",
    "legacy_dev.json": "4ec5b60887e7febcab25895c2ec79ea5a6a6d0466344549da207f1dab2152626",
    "selection.csv": "de1671ea1e8e8da8242f207f8f81bf9e832a0e240b9e9d3872185115cf4ec125",
}
ABC_TRAIN = "8e239a1fefe87c333d0a71909dbf3251dadcd939938e00c8ccaa3feaff61a7fa"
ABC_DEV = "b2fdaca596197085c80b11acda8076875e3a9913baa574b39042472da130a2e9"
PAIRS = {
    "11": ("abc1", "abc1"),
    "31": ("abc3", "abc1"),
    "13": ("abc1", "abc3"),
    "33": ("abc3", "abc3"),
    "old1": ("legacy1", "legacy1"),
    "old8": ("legacy8", "legacy8"),
}
METHODS = {"abc": tuple(PAIRS), "legacy": ("11", "old1", "old8")}
# Keep the historical 360-case panel immutable. The repair is a separate run.
REPAIR_ID = "9f293629518eceba45df364f5c505d652413d82d82542dea715d52348052823d"
QUOTA = {"AA": 5, "AB": 3, "AC": 2, "BA": 3, "BB": 2, "BC": 1, "CA": 2, "CB": 1, "CC": 1}
N = 20
SALT = 2026121801
REPS = 10000


class DiagnosticStudent(Student):
    """Use each head's original normalization with one shared executed plan history."""

    def __init__(self, env, bundle):
        initial, correction = bundle["head_pair"]
        super().__init__(env, correction)
        self.initial = Student(env, initial) if initial["sha256"] != correction["sha256"] else None

    def plan(self, env):
        if self.u is None and self.initial is not None:
            return self.initial.plan(env)
        return super().plan(env)


def pair_id(first, rest):
    return content_hash(dict(kind="cross-abc-legacy-v1", initial=first, correction=rest))


def expected_id(name):
    return pair_id(*(MODELS[k] for k in PAIRS[name]))


def verify_pair(bundle):
    check(set(bundle) == {"head_pair", "sha256"} and len(bundle["head_pair"]) == 2, "bad pair envelope")
    wanted = pair_id(*(m["sha256"] for m in bundle["head_pair"]))
    check(
        wanted == bundle["sha256"] and wanted in ({expected_id(k) for k in PAIRS} | {REPAIR_ID}),
        "wrong or unregistered head combination",
    )
    for m in bundle["head_pair"]:
        pc.verify_policy(m, cfg=CFG)
        name = next(k for k, digest in MODELS.items() if m["sha256"] == digest)
        fit = m["fit_identity"]
        check(
            fit["experiment"] == EXPERIMENTS[name[:-1]]
            and m["seed"] == fit["fit_seed"] == 17
            and "geometry_lock" not in fit
            and m["certifier_q_margin"] == Q
            and m["drag_model"]["sha256"] == teacher_model()["sha256"],
            "incompatible source policy",
        )


def reference_models(folder):
    raw = {key: read(Path(folder) / key[:-1] / "morph" / f"policy_v0{key[-1]}.json") for key in MODELS}
    for key, model in raw.items():
        check(model["sha256"] == MODELS[key], "wrong archived student " + key)
    bundles = {}
    for name, pair in PAIRS.items():
        bundle = dict(sha256=expected_id(name), head_pair=[raw[k] for k in pair])
        verify_pair(bundle)
        bundles[name] = bundle
    return bundles


def _abc_lists():
    blocks = defaultdict(list)
    with (INPUTS / "selection.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            role = r["panel"]
            if role not in ("fit", "holdout", "development"):
                continue
            sid, cid = int(r["scene"]), r["case_id"]
            blocks[role].append(
                dict(
                    case_id=cid,
                    target_id=cid,
                    scenario_id=f"L2_{sid}",
                    scenario=asdict(scenario("L2", sid, CFG)),
                    slot=int(r["slot"]),
                    target=dict(
                        name=cid, range_km=float(r["range_km"]), speed_mps=float(r["speed_mps"])
                    ),
                    stream=17,
                    split=role,
                    support_band=r["support_band"],
                )
            )
    train = blocks["fit"] + blocks["holdout"]
    check(
        content_hash(train) == ABC_TRAIN and content_hash(blocks["development"]) == ABC_DEV,
        "ABC manifests differ from the frozen sources",
    )
    return train, blocks["development"]


def _point(c):
    return c["target"]["range_km"], c["target"]["speed_mps"]


def _pick(name, dev, blocked, coordinates):
    groups = defaultdict(list)
    for x, y in zip(dev[::2], dev[1::2], strict=True):
        sid = x["scenario"]["seed"]
        check(
            x["scenario"] == y["scenario"] == asdict(scenario("L2", sid, CFG))
            and x["scenario_id"] == y["scenario_id"] == f"L2_{sid}",
            "broken scene pair",
        )
        if sid in blocked or _point(x) in coordinates or _point(y) in coordinates:
            continue
        if name == "abc":
            check([x["slot"], y["slot"]] == [0, 1], "ABC slot order")
            band = x["support_band"] + y["support_band"]
            pair = [x, y]
        else:
            band = "FM"
            pair = []
            for slot, c in enumerate((x, y)):
                check(c["case_id"] == f"ld_{sid}_{band[slot]}", "legacy slot order")
                cid = f"legacy17_dev_{sid}_{slot}"
                pair.append(
                    dict(
                        case_id=cid,
                        scenario_id=c["scenario_id"],
                        scenario=c["scenario"],
                        target=dict(c["target"], name=cid),
                        target_id=cid,
                        slot=slot,
                        support_band=band[slot],
                        original_case_id=c["case_id"],
                        original_target_id=c["target_id"],
                    )
                )
        groups[band].append((content_hash([SALT, name, sid]), pair))

    quota = QUOTA if name == "abc" else {"FM": N}
    selected = []
    for key, n in quota.items():
        check(len(groups[key]) >= n, "insufficient disjoint scenarios for " + key)
        selected.extend(sorted(groups[key], key=lambda item: item[0])[:n])
    return [c for _, pair in sorted(selected, key=lambda item: item[0]) for c in pair]


def panels(bundles):
    for name, digest in INPUT_SHA.items():
        check(file_sha256(INPUTS / name) == digest, "altered split " + name)
    abc_train, abc_dev = _abc_lists()
    old_train, old_dev = read(INPUTS / "legacy_train.json"), read(INPUTS / "legacy_dev.json")
    blocked = {int(k.rsplit("_", 2)[1]) for k in teacher_model()["fit_cases"]}
    for bundle in bundles.values():
        for model in bundle["head_pair"]:
            blocked.update(int(k.rsplit("_", 2)[1]) for k in model["fit_cases"])
    train = abc_train + old_train
    blocked.update(c["scenario"]["seed"] for c in train)
    points = {_point(c) for c in train}
    result = {}
    for name, dev in (("abc", abc_dev), ("legacy", old_dev)):
        selected = _pick(name, dev, blocked, points)
        audit.validate_manifest(selected, [NET])
        seeds = {c["scenario"]["seed"] for c in selected}
        goals = {_point(c) for c in selected}
        check(
            len(selected) == len(goals) == 2 * len(seeds) == N * 2
            and seeds.isdisjoint(blocked)
            and goals.isdisjoint(points),
            "panel overlap",
        )
        blocked.update(seeds)
        points.update(goals)
        result[name] = selected
    return result


def _contrast(diff, draws):
    # Keep both targets and every method attached to their disturbance.
    by_scene = diff.reshape(N, 2, 2).mean(axis=1)
    bounds = np.quantile(by_scene[draws].mean(axis=1), [0.025, 0.975], axis=0)
    return {
        metric: dict(delta=float(by_scene[:, j].mean()), interval95=bounds[:, j].tolist())
        for j, metric in enumerate(("hit_rate", "mean_G"))
    }


def summary(blocks, results):
    check(set(blocks) == set(results) == set(METHODS), "incomplete panels")
    rng = np.random.default_rng(SALT)
    report = {}
    for name, methods in METHODS.items():
        cases = blocks[name]
        check(len(cases) == N * 2 and set(results[name]) == set(methods), "incomplete methods")
        manifest = audit.validate_manifest(cases, [NET])
        check(
            all(a["scenario_id"] == b["scenario_id"] for a, b in zip(cases[::2], cases[1::2])),
            "nonadjacent pair",
        )
        table = {}
        scores = {}
        for tag in methods:
            rows = results[name][tag]
            _index(rows, manifest)
            groups = defaultdict(list)
            for c, r in zip(cases, rows, strict=True):
                ctrl = r["controller"]
                check(
                    r["case_id"] == c["case_id"]
                    and ctrl["policy_sha256"] == expected_id(tag)
                    and ctrl["diagnostic_case_sha256"] == content_hash(c)
                    and audit.number(r["wall_s"])
                    and r["wall_s"] >= 0,
                    "diagnostic binding changed",
                )
                groups[c["support_band"]].append(r["hit"])
            table[tag] = np.array([(r["hit"], r["G"]) for r in rows], float)
            scores[tag] = dict(
                n=len(rows),
                hits=int(table[tag][:, 0].sum()),
                mean_G=float(table[tag][:, 1].mean()),
                by_band={k: dict(n=len(v), hits=sum(v)) for k, v in groups.items()},
                categories=dict(Counter(r["failure_category"] for r in rows)),
                worker_seconds=sum(r["wall_s"] for r in rows),
            )
        draws = rng.integers(N, size=(REPS, N))
        contrasts = {}
        pairs = [("11", "old1"), ("11", "old8"), ("old8", "old1")]
        if name == "abc":
            pairs += [("31", "11"), ("33", "13"), ("13", "11"), ("33", "31"), ("33", "11")]
            contrasts["interaction_33-31-13+11"] = _contrast(
                table["33"] - table["31"] - table["13"] + table["11"], draws
            )
        for a, b in pairs:
            diff = table[a] - table[b]
            contrasts[f"{a}-{b}"] = dict(
                _contrast(diff, draws),
                gains=int((diff[:, 0] > 0).sum()),
                losses=int((diff[:, 0] < 0).sum()),
            )
        report[name] = dict(models=scores, comparisons=contrasts, scenarios=N)
    return report


def _bind(blocks, workers, run):
    spec = dict(
        purpose="development_diagnostic_only",
        schema="cross-abc-legacy/1",
        test_used=False,
        diagnostic_only=True,
        seed=17,
        workers=workers,
        model_pins=MODELS,
        inputs=INPUT_SHA,
        experiments=EXPERIMENTS,
        method_heads={k: list(v) for k, v in PAIRS.items()},
        salt=SALT,
        replicates=REPS,
        config_sha256=content_hash(CFG),
        teacher_sha256=teacher_model()["sha256"],
        code_sha256=file_sha256(Path(__file__)),
        batch_size=2 * N,
        abc_pairs=QUOTA,
        legacy_pairs=N,
        batches={},
    )
    heads = {}
    for name, methods in METHODS.items():
        for tag in methods:
            batch = f"cross_{name}_{tag}"
            spec["batches"][batch] = content_hash(blocks[name])
            heads[batch] = expected_id(tag)
    check(content_hash(CFG) == RULES["config"], "changed config")
    if run:
        base = identity(17, "guarded", workers, cohorts.assemble()["manifest"])
        check(
            base["source"]["source_clean"] and base["test_access"] is False,
            "diagnostic requires a verified clean runtime",
        )
        base.pop("id")
    else:
        base = dict(preparation_only=True, runtime_verified=False, test_access=False)
    base.update(diagnostic=spec, head_panel=heads)
    return dict(base, id=content_hash(base))


def execute(root, folder, workers, run=False):
    """Prepare or run. A preparation directory can never become a result directory."""
    root, folder = Path(root).resolve(), Path(folder).resolve()
    check(
        not root.is_relative_to(folder) and not folder.is_relative_to(root), "separate output required"
    )
    check(type(run) is bool and type(workers) is int and 1 <= workers <= 44, "invalid mode or workers")
    if run:
        cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        check(workers <= min(cpu, int(os.environ.get("SLURM_CPUS_PER_TASK", cpu))), "insufficient CPUs")
    models = reference_models(folder)
    blocks = panels(models)
    meta = _bind(blocks, workers, run)
    with _store_initialization_lock(root):
        if root.exists() and any(root.iterdir()):
            check(
                run and (root / "identity.json").is_file() and not (root / "prepared.json").exists(),
                "expected empty output or resumable diagnostic",
            )
        check(
            not (root / "done.json").exists() and not list(root.rglob("errors")), "closed or failed run"
        )
        check_stop(root)
        n = len(meta["head_panel"]) * N * 2
        if not run:
            root.mkdir(parents=True, exist_ok=True)
            record = dict(
                status="PREPARED_ONLY",
                planned=n,
                flights_run=0,
                test_used=False,
                runtime_verified=False,
                experiment=meta["id"],
            )
            for file, obj in (
                ("identity.json", meta),
                ("panel.json", blocks),
                ("prepared.json", record),
            ):
                with (root / file).open("xb") as stream:
                    stream.write(encode(obj) + b"\n")
            return record

        save(root / "identity.json", meta)
        save(root / "panel.json", blocks)
        runtime()
        from .dynamic import mixed

        scheduled = {
            f"cross_{name}_{tag}": (blocks[name], {"morph": models[tag]})
            for name, tags in METHODS.items()
            for tag in tags
        }
        returned = mixed(
            root, meta, "all_cross_panels", scheduled, priority=["abc17_development_37180057_0"]
        )
        results, indices = {}, {}
        for name, methods in METHODS.items():
            results[name] = {}
            for tag in methods:
                batch = f"cross_{name}_{tag}"
                results[name][tag] = returned[batch]["morph"]
                indices[batch] = file_sha256(root / "morph" / batch / "index.json")
        check_stop(root)
        check(
            _bind(panels(reference_models(folder)), workers, True) == meta, "diagnostic identity drift"
        )
        record = dict(
            summary=summary(blocks, results),
            status="COMPLETE",
            experiment=meta["id"],
            indices=indices,
            diagnostic_only=True,
            test_used=False,
            flights=n,
        )
        save(root / "done.json", record)
        return record
