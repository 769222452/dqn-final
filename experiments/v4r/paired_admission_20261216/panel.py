"""Independent crossed diagnostics for the two pinned historical references."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from target_rl.plan_identity import (
    _store_initialization_lock,
    content_hash,
    file_sha256,
)
from target_rl.v4r import paired_evidence as audit
from target_rl.v4r import policy_control as pc

from .batches import check_stop, run_batch, save
from .cohorts import check_disjoint, diagnostic
from .contract import CFG, LOCK, NET, RULES, check, identity, read, runtime
from .diagnostics import crossed_panel


def prepare_panel(design):
    cases = diagnostic(CFG)
    check_disjoint([design], cases)
    plan = RULES["diagnostic"]
    # Use distinct pools for target pairs and disturbances. No historical outcomes enter the draw.
    targets = {
        c["case_id"].rsplit("_", 1)[0]: cases[i : i + 2] for i, c in enumerate(cases[:400]) if i % 2 == 0
    }
    disturbances = {c["scenario_id"]: c for c in cases[400::2]}
    excluded = {
        k
        for block in [*design["train"], *design["gate"], design["dev"]]
        for c in block
        for k in (c["case_id"].rsplit("_", 1)[0], c["scenario_id"])
    }
    cross = crossed_panel(
        list(targets),
        list(disturbances),
        excluded_ids=excluded,
        n_targets=plan["target_pairs"],
        n_disturbances=plan["disturbances"],
        seed=plan["seed"],
    )
    by_pair = defaultdict(list)
    for pair in cross["pairs"]:
        sc = disturbances[pair["disturbance_id"]]
        k = pair["target_id"]
        for row in targets[k]:
            by_pair[k].append(
                dict(
                    row,
                    scenario_id=sc["scenario_id"],
                    scenario=sc["scenario"].copy(),
                    case_id=sc["case_id"][:-1] + row["case_id"][-1],
                )
            )
    batches = {f"diagnostic_{i:02d}": block for i, block in enumerate(by_pair.values())}
    for block in batches.values():
        audit.validate_manifest(block, [NET])
    meta = dict(
        cross,
        batches={k: content_hash(v) for k, v in batches.items()},
        pool_cases=content_hash(cases),
        batch_size=2 * plan["disturbances"],
    )
    return meta, batches


def references(folder):
    ref = RULES["reference"]
    models = {}
    for arm in ("fixed", "morph"):
        path = Path(folder) / arm / f"policy_v{ref[arm]['generation']:02d}.json"
        obj = read(path)
        if arm == "fixed":
            check(
                obj["schema"] == "v4r-fixed-dagger/1"
                and obj["geometry"] == LOCK
                and obj["experiment"] == ref["experiment"],
                "wrong fixed adapter",
            )
            obj = obj["inner"]
        model = pc.verify_policy(obj, cfg=CFG)
        fit = model["fit_identity"]
        check(
            model["sha256"] == ref[arm]["sha256"]
            and fit["experiment"] == ref["experiment"]
            and model["seed"] == fit["fit_seed"] == 17
            and fit.get("geometry_lock") == (LOCK if arm == "fixed" else None),
            "wrong historical reference",
        )
        models[arm] = model
    return models


def controls(events, disturbance_order):
    """Group on the first half only. Describe held-out repeats with equal group size."""
    split = len(disturbance_order) // 2
    screen = disturbance_order[:split]
    confirm = disturbance_order[split:]
    groups = {"never": [], "mixed": [], "always": []}
    for target, obs in events.items():
        hits = sum(obs[d] == "COMPLETED_HIT" for d in screen)
        label = "never" if hits == 0 else "always" if hits == len(screen) else "mixed"
        groups[label].append(target)
    n = min(map(len, groups.values()))
    comparisons = {}
    for label, pool in groups.items():
        selected = sorted(pool, key=lambda t: content_hash([RULES["diagnostic"]["seed"], t]))[:n]
        outcomes = Counter(events[t][d] for t in selected for d in confirm)
        comparisons[label] = dict(
            available=len(pool),
            targets=selected,
            n=len(selected) * len(confirm),
            hits=outcomes["COMPLETED_HIT"],
            categories=outcomes,
        )
    return dict(
        screen=screen,
        confirm=confirm,
        per_group=n,
        groups=comparisons,
        status="DESCRIPTIVE_ONLY" if n else "INSUFFICIENT_EVIDENCE",
    )


def summarize(blocks, results):
    check(set(blocks) == set(results) and bool(blocks), "missing panel block")
    summaries = {}
    for arm in ("fixed", "morph"):
        groups = {"target": defaultdict(Counter), "disturbance": defaultdict(Counter)}
        counts = Counter()
        seen = set()
        events = defaultdict(dict)
        for name, cases in blocks.items():
            for c, r in zip(cases, results[name][arm], strict=True):
                pair = (c["target_id"], c["scenario_id"])
                check(
                    pair not in seen and c["case_id"] == r["case_id"] and r["scenario_id"] == pair[1],
                    "duplicate or misaligned panel result",
                )
                seen.add(pair)
                category = r["failure_category"]
                events[pair[0]][pair[1]] = category
                counts[category] += 1
                groups["target"][pair[0]][category] += 1
                groups["disturbance"][pair[1]][category] += 1
        check(len(seen) == len(groups["target"]) * len(groups["disturbance"]), "incomplete panel")
        order = [c["scenario_id"] for c in next(iter(blocks.values()))[::2]]
        summaries[arm] = dict(
            n=len(seen),
            hits=counts["COMPLETED_HIT"],
            categories=counts,
            balanced_controls=controls(events, order),
            **groups,
        )
    return dict(diagnostic_only=True, arms=summaries, test_used=False)


def execute_panel(root, folder, design, meta):
    root = Path(root).resolve()
    folder = Path(folder).resolve()
    check(
        folder != root and folder not in root.parents and root not in folder.parents,
        "separate output required",
    )
    check(
        meta["source"]["source_clean"] and meta["seed"] == 17 and meta["variant"] == "guarded",
        "historical panel requires a clean, distinct seed 17 study",
    )
    check(identity(17, "guarded", meta["workers"], design["manifest"]) == meta, "changed identity")
    panel, blocks = prepare_panel(design)
    models = references(folder)

    def bind(base):
        data = dict(base, diagnostic=panel)
        del data["id"]
        return dict(data, id=content_hash(data))

    with _store_initialization_lock(root):
        if root.exists() and any(root.iterdir()):
            check((root / "identity.json").is_file(), "unbound output directory")
        check_stop(root)
        check(
            not (root / "done.json").exists() and not list(root.rglob("errors")),
            "closed or failed panel",
        )
        bound = bind(meta)
        save(root / "identity.json", bound)
        save(root / "diagnostic_cases.json", blocks)
        runtime()
        results = {}
        for k, v in blocks.items():
            check_stop(root)
            results[k] = run_batch(root, bound, k, NET, v, models)
        check(
            bind(identity(17, "guarded", meta["workers"], design["manifest"])) == bound,
            "panel identity changed",
        )
        indices = {
            f"{arm}/{k}": file_sha256(root / arm / k / "index.json") for k in blocks for arm in models
        }
        save(
            root / "done.json",
            dict(summarize(blocks, results), status="COMPLETE", experiment=bound["id"], indices=indices),
        )
