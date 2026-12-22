"""Round-qualified visits. The internal validation fold is fixed across generations."""

from __future__ import annotations

import io
from collections import Counter

import numpy as np

from target_rl.plan_identity import content_hash, file_sha256
from target_rl.v4r import policy_control as pc

from experiments.v4r.full_dagger_convergence_20261210.convergence import assess
from .batches import atom, expected_digest, is_area_pilot, payload, pilot_entry, save
from .contract import CFG, LABEL, LOCK, REV, RULES, P, Q, check, read, teacher_model
from .diagnostics import summarize_labels
from .weighting import Projection, behavior_id
from . import correction, dual


def rname(i):
    return f"round_{i:02d}"


def dname(n):
    return f"development_v{n:02d}"


def model_path(root, n):
    return root / f"policy_v{n:02d}.json"


def readout(model, key, X):
    return dual.probability(model, key, X)


def mse(policy, key):
    diag = policy["dual"]["rmse"] if dual.is_dual(policy) else policy["correction_diagnostics"]
    return float(np.mean(np.square(policy["plan_diagnostics"][key] + diag[key])))


def reference_loss(agg, policy):
    """Compare all generations on exactly the R0 internal validation labels."""
    examples = {"plan": [], "correction": []}
    for i, (name, x, _) in enumerate(agg.samples):
        if not name.startswith("r0_"):
            break
        if agg.groups[i] not in agg.held:
            continue
        for j, status in enumerate(agg.st[i]):
            if status in pc.TRAINABLE_LABEL_STATUSES:
                examples["plan" if j == 0 else "correction"].append((x[j], agg.targets[i][j]))
    out = {}
    for head, values in examples.items():
        check(values, "missing R0 reference labels")
        x, y = map(np.asarray, zip(*values))
        if head == "plan":
            lo, hi = np.array(policy["bounds"])
            y = (y - lo) / (hi - lo)
        else:
            y = (y - x[:, -6:] + pc.DELTA) / (2 * pc.DELTA)
        diff = readout(policy, head + "_head", x) - y
        out[head] = dict(n=len(values), mse=float(np.mean(diff**2)))
    # The validation reference must not grow as the later training rounds accumulate.
    from types import SimpleNamespace

    ids = [i for i, (name, _, _) in enumerate(agg.samples) if name.startswith("r0_")]
    view = SimpleNamespace(
        samples=[agg.samples[i] for i in ids],
        groups=[agg.groups[i] for i in ids],
        statuses=[agg.st[i] for i in ids],
        targets=[agg.targets[i] for i in ids],
    )
    folds = correction.examples(view, agg.held, agg.morph)
    out["correction_by_change"] = dual.scores(policy, folds, agg.morph)[0]["holdout"]
    return out


class NoNovelLabels(RuntimeError):
    """A complete collection produced no new effective fit labels."""


class Aggregate:
    def __init__(self, morph, meta, held):
        self.meta = meta
        self.held = set(held)
        check(
            content_hash(sorted(self.held)) == meta["design"]["holdout_sha256"]
            and len(self.held)
            == (meta["design"]["plan"]["held_scenes"] if meta["variant"] == "balanced" else 100),
            "unbound internal holdout",
        )
        self.visit_keys = []
        # Reconstructed in order on resume. Resolve only the active parent's first head.
        self.anchor_sources = {}
        self.visits = []
        check(type(morph) is bool, "invalid arm")
        self.morph = morph
        self.samples, self.groups, self.st, self.targets = [], [], [], []
        self.indices, self.short, self.history = [], [], []
        self.probe = None

    def add(self, root, i, seq, cohort, collector):
        pilot = is_area_pilot(self.meta)
        panel = (
            pilot_entry(self.meta, rname(i), LABEL)
            if pilot
            else self.meta["design"]["train"][i if self.meta["variant"] == "fresh" else 0]
        )
        check(
            i == len(self.indices)
            and len(seq) == len(cohort) == panel["n"]
            and content_hash(cohort) == expected_digest(self.meta, rname(i), LABEL),
            "wrong collection or round",
        )
        folder = root / rname(i)
        manifest = read(folder / "binding.json")
        idx = read(folder / "index.json")
        binding = content_hash({k: v for k, v in manifest.items() if k != "binding"})
        check(
            manifest["experiment"] == self.meta["id"]
            and manifest["binding"] == idx["binding"] == binding
            and manifest["name"] == rname(i)
            and manifest["mode"] == LABEL
            and manifest["seed"] == self.meta["seed"]
            and manifest["n"] == len(cohort)
            and manifest["teacher"] == teacher_model()["sha256"]
            and (manifest["actor"] is None) == (i == 0)
            and manifest["actor"] == (collector["sha256"] if collector else None)
            and manifest["morph"] is self.morph
            and manifest["cases_sha256"] == content_hash(cohort),
            "invalid training evidence",
        )
        entry = dict(
            round=i,
            actor=manifest["actor"],
            collector_behavior=behavior_id(collector),
            binding=manifest["binding"],
            cases_sha256=manifest["cases_sha256"],
            index_sha256=file_sha256(folder / "index.json"),
        )
        visits = []
        check(
            [(r["case_id"], r["record_sha256"]) for r in seq]
            == [(r["case_id"], r["record_sha256"]) for r in idx["records"]],
            "sample index mismatch",
        )
        index, first, later, ids = [], [], [], []
        for j, (row, case) in enumerate(zip(seq, cohort)):
            key = case["case_id"]
            d, digest = payload(
                folder / "records" / (key + ".json.gz"),
                case,
                LABEL,
                entry["binding"],
                entry["actor"],
                self.morph,
            )
            check(
                row["case_id"] == key
                and digest == row["record_sha256"]
                and d["row"] == {k: v for k, v in row.items() if k != "record_sha256"},
                "sample mismatch " + key,
            )
            labels = d["labels"]
            statuses = np.asarray([e[3] for e in labels], dtype=str)
            index.append(
                dict(
                    case=key,
                    n_plans=len(labels),
                    label_status_counts=dict(Counter(statuses.tolist())),
                )
            )
            visits.append(
                dict(
                    case_id=key,
                    statuses=statuses.tolist(),
                    fold="holdout" if key.rsplit("_", 1)[0] in self.held else "fit",
                    failure_category=row["failure_category"],
                )
            )
            # Count every visit. The stock fitter requires at least one correction.
            if len(labels) < 2:
                self.short.append((i, key))
                continue
            obs = np.asarray([e[0] for e in labels], float)
            self.visit_keys.append(key)
            self.samples.append((f"r{i}_{key}", obs, np.asarray([e[1] for e in labels], float)))
            self.groups.append(key.rsplit("_", 1)[0])
            self.st.append(statuses)
            self.targets.append(np.asarray([e[2] for e in labels], float))
            if i == 0 and j < 128 and (not pilot or self.groups[-1] not in self.held):
                first.append(obs[:1])
                later.append(obs[1:])
                ids.append(key)
        self.visits.append(summarize_labels(visits))
        missing = sorted(
            {c["case_id"][:-2] for c in cohort}
            - {c["case"][:-2] for c in index if c["n_plans"] >= 2}
        )
        self.visits[-1]["missing_scenarios_after_short_filter"] = missing
        save(folder / "label_summary.json", self.visits[-1])
        check(not missing, f"short traces remove entire scenarios: {missing}")
        self.indices.append(dict(flights=index))
        self.history.append(entry)
        if i == 0:
            check(first and later, "no complete R0 states for policy probe")
            self.probe = dict(
                first=np.concatenate(first),
                later=np.concatenate(later),
                case_ids=np.asarray(ids),
                index_sha256=np.asarray(entry["index_sha256"]),
            )
            path = root / "fixed_training_probe.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as p:
                    check(
                        set(p.files) == set(self.probe)
                        and all(
                            p[k].dtype == a.dtype and np.array_equal(p[k], a)
                            for k, a in self.probe.items()
                        ),
                        "probe changed",
                    )
            else:
                stream = io.BytesIO()
                np.savez_compressed(stream, **self.probe)
                atom(path, stream.getvalue())

    def fit(self, root, n, *, warm_parent=None):
        check(
            len(self.indices) == n and self.held < set(self.groups),
            "invalid collection history or missing fold",
        )
        mode = RULES["variants"][self.meta["variant"]]
        seed = self.meta["seed"]
        view = Projection(
            self.samples, self.visit_keys, self.groups, self.st, self.targets, self.held, n
        )
        self.weighting = view.ledger
        save(root / rname(n - 1) / "effective_weights.json", view.ledger)
        if view.ledger["new_fit_labels"] == 0:
            raise NoNovelLabels("No new effective training examples. No candidate was fitted.")
        params = dict(
            weighting=view.ledger,
            experiment=self.meta["id"],
            fit_seed=seed,
            plan_data=self.history.copy(),
            id=content_hash(self.history),
            repeated_scenarios=True,
            variant=self.meta["variant"],
            holdout_sha256=content_hash(sorted(self.held)),
            label_contract=dict(
                schema=REV["label_contract"], fit_mode="use_validated_executable_training_targets"
            ),
            teacher=teacher_model()["sha256"],
        )
        if not self.morph:
            params["geometry_lock"] = LOCK
        anchor = None
        if mode["unique_first"]:
            signature, expected = view.signature, view.first_counts
            params["initial_data_sha256"] = signature
            if mode.get("anchor_first") and n > 1:
                active = self.history[-1]["actor"]
                check(active in self.anchor_sources, "unknown first-head parent")
                version, digest = self.anchor_sources[active]
                base = dual.primary(dual.verify(read(model_path(root, version))))
                old = base["fit_identity"]
                check(
                    old["experiment"] == self.meta["id"]
                    and old["variant"] == self.meta["variant"]
                    and old["plan_data"] == self.history[:version]
                    and old.get("geometry_lock") == params.get("geometry_lock")
                    and base["sha256"] == digest,
                    "first-head reference changed",
                )
                # If new first labels passed the short-visit filter, refit both heads.
                # The refit becomes eligible to anchor only after its own admission.
                if old["initial_data_sha256"] == signature:
                    anchor = base
                    params["anchor_sha256"] = base["sha256"]
        path = model_path(root, n)
        # A plain checkpoint and a two-network checkpoint have distinct schemas.
        # Keep both references, including a rejected auxiliary head, on resume.
        use_dual = self.meta["correction_mode"] == "dual"
        base_path = root / f"uniform_v{n:02d}.json" if use_dual else path
        aux_path = root / f"changed_v{n:02d}.json"
        if path.exists():
            check(
                base_path.is_file() and (not use_dual or aux_path.is_file()),
                "missing source checkpoint for existing model",
            )
        fit = pc.fit_policy
        if warm_parent is not None:
            from functools import partial
            from .core_warm import fit_warm
            check(self.meta["design"]["name"] == "L2-core-readiness-v1" and self.morph
                  and n == 2 and not use_dual and anchor is None
                  and warm_parent["sha256"] == self.history[-1]["actor"] == self.meta["design"]["plan"]["v1"],
                  "unknown warm parent")
            params["warm_parent_sha256"] = warm_parent["sha256"]
            fit = partial(fit_warm, warm_parent)
        if not base_path.exists():
            model = fit(
                samples=view.samples,
                drag_model=teacher_model(),
                certifier_q_margin=Q,
                hidden=pc.HIDDEN,
                seed=seed,
                fit_identity=params,
                scenario_groups=view.groups,
                holdout_groups=sorted(self.held),
                label_statuses=view.statuses,
                initial_case_keys=view.keys if mode["unique_first"] else None,
                training_targets=view.targets,
                initial_anchor=anchor,
            )
            pc.verify_policy(model, cfg=CFG)
            view.verify(model)
            save(base_path, model)
        m = pc.verify_policy(read(base_path), cfg=CFG)
        check(
            m["schema"] == (pc.ANCHORED_SCHEMA if anchor else pc.STATUS_SCHEMA)
            and m["seed"] == seed
            and m["fit_identity"] == params
            and m["holdout_scenarios"] == sorted(self.held)
            and m["training"] == pc.TRAIN
            and m["hidden"] == pc.HIDDEN
            and m["drag_model"]["sha256"] == params["teacher"]
            and m["certifier_q_margin"] == Q,
            "cached policy identity mismatch",
        )
        check(("first_weighting" in m) == mode["unique_first"], "first-sample weighting mismatch")
        if mode["unique_first"]:
            check(m["first_weighting"] == expected, "incorrect effective initial counts")
        if anchor:
            check(
                m["plan_head"] == anchor["plan_head"]
                and m["plan_diagnostics"] == anchor["plan_diagnostics"]
                and m["initial_scale"]
                == dict(source=anchor["sha256"], mean=anchor["obs_mean"], std=anchor["obs_std"]),
                "initial head or scale changed",
            )
        counts = view.verify(m)
        parts = correction.examples(view, self.held, self.morph)
        selected, screen = m, None
        if use_dual:
            if not aux_path.exists():
                auxiliary, _ = correction.apply_loss(m, parts, self.morph, correction.CHANGED)
                save(aux_path, auxiliary)
            auxiliary = pc.verify_policy(read(aux_path), cfg=CFG)
            selected, screen = dual.combine(m, auxiliary, parts, self.morph)
            save(path, selected)
        record = dict(
            mode=self.meta["correction_mode"],
            selected=selected["sha256"],
            dual_active=dual.is_dual(selected),
            screen=screen,
            scores=dual.scores(selected, parts, self.morph)[0],
        )
        save(root / f"correction_{n:02d}.json", record)
        if mode.get("anchor_first"):
            self.anchor_sources[selected["sha256"]] = (
                (version, digest) if anchor else (n, m["sha256"])
            )
        return selected, counts


def metrics(root, agg, i, parent, previous, current, counts, train_rows, dev_rows):
    n = i + 1
    check(
        len(dev_rows) == agg.meta["design"]["dev"]["n"]
        and len(train_rows) == len(agg.indices[i]["flights"]),
        "incomplete generation",
    )
    check(
        (parent is None) == (i == 0)
        and (previous is None) == (i == 0)
        and agg.history[i]["actor"] == (None if parent is None else parent["sha256"]),
        "changed collector",
    )
    check(
        current["holdout_scenarios"] == (previous or current)["holdout_scenarios"],
        "holdout fold changed between generations",
    )
    diff = (
        1.0
        if previous is None
        else float(
            np.mean(
                [
                    np.mean(
                        np.abs(
                            readout(previous, head, agg.probe[group])
                            - readout(current, head, agg.probe[group])
                        )
                    )
                    for head, group in [("plan_head", "first"), ("correction_head", "later")]
                ]
            )
        )
    )
    # The fixed arm's extra three-output diagnostic never enters the stopping rule.
    active_delta = diff
    if previous is not None and not agg.morph:
        active_delta = float(
            np.mean(
                [
                    np.mean(
                        np.abs(
                            readout(previous, head, agg.probe[group])[:, :3]
                            - readout(current, head, agg.probe[group])[:, :3]
                        )
                    )
                    for head, group in [("plan_head", "first"), ("correction_head", "later")]
                ]
            )
        )
    hits = sum(r["hit"] for r in dev_rows)
    visits = agg.indices[i]["flights"]
    statuses = Counter()
    for visit in visits:
        statuses.update(visit["label_status_counts"])
    return dict(
        seed=agg.meta["seed"],
        generation=n,
        round=f"R{i}",
        experiment=agg.meta["id"],
        collection_parent=agg.history[i]["actor"],
        morph=agg.morph,
        training_error=mse(current, "train_rmse"),
        internal_validation_error=mse(current, "holdout_rmse"),
        fixed_r0_internal=reference_loss(agg, current),
        correction_sha256=content_hash(read(root / f"correction_{n:02d}.json")),
        development_cases=len(dev_rows),
        development_hits=hits,
        development_hit_rate=hits / len(dev_rows),
        development_mean_G=float(np.mean([r["G"] for r in dev_rows])),
        development_categories=dict(Counter(r["failure_category"] for r in dev_rows)),
        collection_categories=dict(Counter(r["failure_category"] for r in train_rows)),
        collection_hits=sum(r["hit"] for r in train_rows),
        collection_cases=len(train_rows),
        collection_actor="student" if parent else "teacher",
        collection_label_counts=dict(statuses),
        collection_skipped_short=sum(x["n_plans"] < 2 for x in visits),
        fit_counts=counts,
        effective_weights=agg.weighting,
        initial_weighting=current.get("first_weighting"),
        initial_anchor=current["fit_identity"].get("anchor_sha256"),
        initial_mode=(
            "REUSED"
            if "anchor_sha256" in current["fit_identity"]
            else "REFIT_NEW_LABELS"
            if i and RULES["variants"][agg.meta["variant"]].get("anchor_first")
            else "FIT"
        ),
        normalized_policy_difference=diff,
        active_policy_difference=active_delta,
        model_sha256=current["sha256"],
        file_sha256=file_sha256(model_path(root, n)),
        collection_sha256=file_sha256(root / rname(i) / "index.json"),
        development_sha256=file_sha256(root / dname(n) / "index.json"),
        probe_sha256=file_sha256(root / "fixed_training_probe.npz"),
        collected_worker_seconds=sum(r["wall_s"] for r in train_rows),
        dev_worker_seconds=sum(r["wall_s"] for r in dev_rows),
    )


def decision(hist):
    return assess(hist, P["convergence"], P["minimum_generations"], P["maximum_generations"])


def choose(hist):
    return max(
        hist, key=lambda r: (r["development_hits"], r["development_mean_G"], -r["generation"])
    )
