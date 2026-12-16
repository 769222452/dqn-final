"""Frozen two-by-two attribution. No training, checkpoint selection or final tests."""

from __future__ import annotations

import gzip
import os
from collections import Counter

import numpy as np

from target_rl.plan_identity import _store_initialization_lock, content_hash, file_sha256
from target_rl.v4r import paired_evidence as audit
from target_rl.v4r import policy_control as pc

from .actors import Student
from .admission import _index
from .batches import check_stop, run_batch, save
from .cohorts import DIAGNOSTIC_START, RESERVED_TEST, _pairs, build, diagnostic
from .contract import CFG, NET, P, Q, RULES, check, identity, read, runtime, sha, teacher_model

SPEC = RULES["head_panel"]
PAIRS = {"A": (8, 8), "B": (9, 8), "C": (8, 9), "D": (9, 9)}


class DiagnosticStudent(Student):
    """Each component keeps its own weights and scaler, all feedback stays with the actor."""

    def __init__(self, env, bundle):
        first, rest = bundle["head_pair"]
        super().__init__(env, rest)
        self.initial = Student(env, first) if first["sha256"] != rest["sha256"] else None

    def plan(self, env):
        if self.u is None and self.initial is not None:
            return self.initial.plan(env)
        return super().plan(env)


def pair_id(initial, correction):
    return content_hash(dict(kind="initial-correction-v1", initial=initial, correction=correction))


def expected_id(arm):
    a, b = PAIRS[arm]
    return pair_id(SPEC["morph_models"][str(a)], SPEC["morph_models"][str(b)])


def verify_pair(bundle):
    initial, correction = bundle["head_pair"]
    for model in (initial, correction):
        pc.verify_policy(model, cfg=CFG)
        fit = model["fit_identity"]
        check(
            model["sha256"] in SPEC["morph_models"].values()
            and model["seed"] == fit["fit_seed"] == 17
            and fit["experiment"] == RULES["reference"]["experiment"]
            and "geometry_lock" not in fit
            and model["drag_model"]["sha256"] == teacher_model()["sha256"]
            and model["certifier_q_margin"] == Q,
            "not a pinned historical student",
        )
    check(bundle["sha256"] == pair_id(initial["sha256"], correction["sha256"]), "head order")


def reference_models(folder):
    """Use the original two JSON checkpoints or the pinned, verified compact archive."""
    compact = folder / "frozen.sha256"
    digests = {}
    if compact.is_file():
        raw = compact.read_bytes()
        check(sha(raw) == SPEC["reference_archive"], "historical manifest changed")
        digests = {name: h for h, name in (line.split("  ") for line in raw.decode().splitlines())}
    models = {}
    for version in (8, 9):
        if digests:
            key = f"data/frozen_{version:02d}.json.gz"
            packed = (folder / key).read_bytes()
            check(sha(packed) == digests[key], "archived checkpoint changed")
            model = audit.strict_json(gzip.decompress(packed).decode("utf8"))
        else:
            model = read(folder / "morph" / f"policy_v{version:02d}.json")
        check(model["sha256"] == SPEC["morph_models"][str(version)], "wrong reference version")
        models[version] = model
    bundles = {}
    for name, (a, b) in PAIRS.items():
        pair = dict(
            head_pair=[models[a], models[b]],
            sha256=pair_id(models[a]["sha256"], models[b]["sha256"]),
        )
        verify_pair(pair)
        bundles[name] = pair
    return bundles


def panels(design):
    n, start = SPEC["scenario_count"], SPEC["base_seed"]
    check(DIAGNOSTIC_START + 400 <= start and start + n <= RESERVED_TEST[0], "panel namespace")
    source = _pairs(CFG, start, n)

    def point(c):
        return c["target"]["range_km"], c["target"]["speed_mps"]

    held = {point(c) for c in source}
    check(len(held) == 2 * n, "duplicate diagnostic target")
    for cohort in [*design["train"], *design["gate"], design["dev"], diagnostic(CFG)]:
        check(
            all(
                not start <= c["scenario"]["seed"] < start + n and point(c) not in held
                for c in cohort
            ),
            "diagnostic overlap",
        )
    # Each sign is its own panel. Keep the environmental realization and coordinates paired.
    limit = int(round(10 * CFG["disturbance"]["initial_dv_mps"]))
    rng = np.random.default_rng(SPEC["sampling_seed"])
    edges = np.linspace(0, limit, n + 1, dtype=int)
    check(edges[0] == 0 and np.min(np.diff(edges)) >= 1, "invalid diagnostic bins")
    sizes = rng.permutation(rng.integers(edges[:-1] + 1, edges[1:] + 1)) / 10.0
    out = {}
    for sign, multiplier in (("minus", -1), ("plus", 1)):
        out[sign] = [
            dict(c, scenario=dict(c["scenario"], dv=float(multiplier * sizes[j // 2])))
            for j, c in enumerate(source)
        ]
        audit.validate_manifest(out[sign], [NET])
    return out


def summary(blocks, results):
    """Keep both F/M, both signs and every method together in each sampled scenario."""
    n = SPEC["scenario_count"]
    check(set(blocks) == {"minus", "plus"} and set(results) == set(blocks), "missing sign")
    report, values = {}, {}
    for sign in ("minus", "plus"):
        cohort = blocks[sign]
        audit.validate_manifest(cohort, [NET])
        check(len(cohort) == n * 2 and set(results[sign]) == set(PAIRS), "incomplete panel")
        for j, (c, other) in enumerate(zip(cohort, blocks["minus"], strict=True)):
            sc = c["scenario"]
            check(
                c["case_id"].endswith("_" + "FM"[j % 2])
                and c["scenario_id"] == cohort[j // 2 * 2]["scenario_id"]
                and (sc["dv"] < 0 if sign == "minus" else sc["dv"] > 0)
                and dict(c, scenario=dict(sc, dv=-abs(sc["dv"]))) == other,
                "unpaired condition",
            )
        report[sign] = {}
        for arm in PAIRS:
            seq = results[sign][arm]
            check(len(seq) == n * 2, "partial evaluation")
            _index(seq, audit.validate_manifest(cohort, [NET]))
            for row, case in zip(seq, cohort, strict=True):
                ctrl = row.get("controller", {})
                check(
                    ctrl.get("policy_sha256") == expected_id(arm)
                    and ctrl.get("diagnostic_case_sha256") == content_hash(case),
                    "changed diagnostic model or signed condition",
                )
                check(
                    row["case_id"] == case["case_id"]
                    and row["scenario_id"] == case["scenario_id"]
                    and row["hit"] is (row["failure_category"] == "COMPLETED_HIT")
                    and audit.number(row["G"])
                    and audit.number(row["wall_s"])
                    and row["wall_s"] >= 0,
                    "unaligned result",
                )
            x = np.array([(r["hit"], r["G"]) for r in seq], float).reshape(n, 2, 2)
            values[sign, arm] = x
            y = np.array([r["hit"] for r in results[sign]["A"]], bool)
            b = x[:, :, 0].reshape(-1).astype(bool)
            report[sign][arm] = dict(
                n=len(seq),
                hits=int(b.sum()),
                mean_G=float(x[:, :, 1].mean()),
                F=int(b[::2].sum()),
                M=int(b[1::2].sum()),
                gains_vs_A=int((b & ~y).sum()),
                losses_vs_A=int((~b & y).sum()),
                outcomes=dict(Counter(r["failure_category"] for r in seq)),
                worker_seconds=sum(r["wall_s"] for r in seq),
            )

    # Axes after stacking: scenario, sign, stratum, metric.
    pairs = {k: np.stack([values[sign, k] for sign in ("minus", "plus")], axis=1) for k in PAIRS}
    a, b, c, d = pairs.values()
    rng = np.random.default_rng(SPEC["sampling_seed"])
    index = rng.integers(n, size=(SPEC["replicates"], n))

    def paired(array):
        v = array.mean(axis=(1, 2))
        q = np.quantile(v[index].mean(1), [0.025, 0.975], axis=0)
        return {
            key: dict(delta=float(v[:, j].mean()), interval95=q[:, j].tolist())
            for j, key in enumerate(("rate", "G"))
        }

    comparisons = {
        k: paired(x)
        for k, x in {
            "B-A": b - a,
            "D-C": d - c,
            "C-A": c - a,
            "D-B": d - b,
            "D-B-C+A": d - b - c + a,
        }.items()
    }
    signed = {}
    for key, array in pairs.items():
        signed[key] = {}
        for i, layer in enumerate("FM"):
            minus = array[:, 0, i, 0].astype(bool)
            plus = array[:, 1, i, 0].astype(bool)
            signed[key][layer] = dict(
                n=n,
                both=int((minus & plus).sum()),
                neither=int((~minus & ~plus).sum()),
                only_minus=int((minus & ~plus).sum()),
                only_plus=int((plus & ~minus).sum()),
                plus_minus=paired(array[:, 1:2, i : i + 1] - array[:, 0:1, i : i + 1]),
            )
    return dict(
        diagnostic_only=True,
        test_used=False,
        scenarios=n,
        conditions=n * 4,
        flights=n * 16,
        same_target_sign_contrasts=signed,
        by_sign=report,
        paired=comparisons,
        cumulative_worker_seconds=sum(
            s["worker_seconds"] for z in report.values() for s in z.values()
        ),
    )


def execute(root, folder, workers, run):
    root, folder = root.resolve(), folder.resolve()
    check(not (root.is_relative_to(folder) or folder.is_relative_to(root)), "use separate paths")
    check(type(workers) is int and 1 <= workers <= 44, "invalid workers")
    if run:
        cpu = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
        check(
            workers <= min(cpu, int(os.environ.get("SLURM_CPUS_PER_TASK", cpu))),
            "insufficient CPUs",
        )
    models = reference_models(folder)
    design = build(CFG, 17, P["maximum_generations"])
    blocks = panels(design)
    tasks = {f"heads_{side}_{key}": (side, key) for side in blocks for key in PAIRS}

    def bind():
        base = identity(17, "guarded", workers, design["manifest"])
        base.pop("id")
        base["diagnostic"] = dict(
            batches={k: content_hash(blocks[s]) for k, (s, _) in tasks.items()},
            batch_size=2 * SPEC["scenario_count"],
            protocol=SPEC,
        )
        base["head_panel"] = {k: models[key]["sha256"] for k, (_, key) in tasks.items()}
        return dict(base, id=content_hash(base))

    meta = bind()
    with _store_initialization_lock(root):
        if root.exists() and any(root.iterdir()):
            check(
                run
                and (root / "identity.json").is_file()
                and not (root / "prepared.json").exists(),
                "use a fresh output or resume a run",
            )
        check(
            not (root / "done.json").exists() and not list(root.rglob("errors")),
            "closed or failed run",
        )
        check_stop(root)
        if run:
            check(meta["source"]["source_clean"], "diagnostic requires clean source")
        save(root / "identity.json", meta)
        save(root / "panel.json", blocks)
        if not run:
            record = dict(
                status="PREPARED_ONLY",
                planned=len(tasks) * meta["diagnostic"]["batch_size"],
                flights_run=0,
                source_clean=meta["source"]["source_clean"],
                test_used=False,
                experiment=meta["id"],
            )
            save(root / "prepared.json", record)
            return record

        runtime()
        results = {side: {} for side in blocks}
        indices = {}
        for name, (side, key) in tasks.items():
            result = run_batch(root, meta, name, NET, blocks[side], {"morph": models[key]})
            results[side][key] = result["morph"]
            indices[name] = file_sha256(root / "morph" / name / "index.json")
        check(bind() == meta, "study identity changed")
        record = dict(
            summary(blocks, results), status="COMPLETE", experiment=meta["id"], indices=indices
        )
        save(root / "done.json", record)
        return record
