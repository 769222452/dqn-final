"""Keep holds eligible, distinguish them from executable changes at fit and validation."""

from copy import deepcopy
import numpy as np
from target_rl.v4r import policy_control as pc
from .contract import CFG, check, content_hash

EPS = 1e-12
UNIFORM = "uniform"
CHANGED = "changed_x2"


def protocol(mode):
    check(mode in (UNIFORM, CHANGED), "unregistered correction loss")
    return dict(
        schema="v4r-correction-loss/1",
        mode=mode,
        eps=EPS,
        changed_weight=2 if mode == CHANGED else 1,
        hold_weight=1,
        change_on="executable_target_minus_retained_plan",
        scaler="original_unweighted",
        validation="original_unweighted",
        no_change_to_admission=True,
    )


def examples(view, held, morph):
    """Keep the original head split, label qualification and case order."""
    dim = 6 if morph else 3
    parts = {"fit": [], "holdout": []}
    for (_, x, _), group, status, target in zip(
        view.samples, view.groups, view.statuses, view.targets, strict=True
    ):
        check(
            len(x) == len(target) == len(status) and set(status) <= pc.LABEL_STATUSES,
            "invalid correction rows",
        )
        keep = np.isin(status[1:], list(pc.TRAINABLE_LABEL_STATUSES))
        delta = target[1:][keep] - x[1:, -6:][keep]
        check(
            np.isfinite(delta).all()
            and np.all(np.abs(delta) <= pc.DELTA + EPS)
            and (morph or np.all(delta[:, 3:] == 0)),
            "invalid executable change",
        )
        changed = (np.abs(delta[:, :dim]) > EPS).any(axis=1)
        y = (delta + pc.DELTA) / (2 * pc.DELTA)
        parts["holdout" if group in held else "fit"].append((x[1:][keep], y, changed))
    out = {}
    for k, records in parts.items():
        check(records, "missing correction fold")
        x, y, changed = (np.concatenate(col) for col in zip(*records, strict=True))
        check(len(y) and np.isfinite(x).all(), "empty or nonfinite correction fold")
        out[k] = x, y, changed
    return out


def evaluate(model, block, morph):
    """No replication of validation rows or denominator changes, even for fixed flight."""
    x, y, changed = block
    mean, std = pc.feature_scale(model, initial=False)
    logits = pc.forward([np.asarray(p) for p in model["correction_head"]], (x - mean) / std)[0]
    residual = 1 / (1 + np.exp(-logits)) - y
    per_item = np.mean(residual[:, : 6 if morph else 3] ** 2, axis=1)
    check(np.isfinite(per_item).all(), "invalid predictions")
    scores = {}
    for name, idx in [("all", np.ones_like(changed)), ("changed", changed), ("hold", ~changed)]:
        scores[name] = dict(n=int(idx.sum()), mse=float(per_item[idx].mean()) if idx.any() else None)
    return scores, np.sqrt((residual**2).mean(axis=0)).tolist()


def apply_loss(reference, parts, morph, mode):
    """An integer-weighted sampling distribution for the correction optimizer only.

    Optimizer, step ceiling, natural early-stop set and seed stay unchanged. Raw
    labels, the initial head and all normalization parameters remain frozen.
    """
    pc.verify_policy(reference, cfg=CFG)
    rule = protocol(mode)
    for name, key in (("fit", "train"), ("holdout", "holdout")):
        check(
            len(parts[name][0]) == reference["label_training"][key + "_correction_labels"],
            "effective correction count mismatch",
        )
    before = {k: evaluate(reference, v, morph)[0] for k, v in parts.items()}
    if mode == UNIFORM:
        return reference, before
    check("correction_loss" not in reference["fit_identity"], "already weighted model")
    x, y, changed = parts["fit"]
    vx, vy, _ = parts["holdout"]
    mean, std = pc.feature_scale(reference, initial=False)
    reps = np.where(changed, rule["changed_weight"], rule["hold_weight"])
    ids = np.repeat(np.arange(len(x)), reps)
    params, diagnostics = pc._train_head(
        ((x - mean) / std)[ids],
        y[ids],
        (vx - mean) / std,
        vy,
        reference["hidden"],
        reference["seed"] + 1,
        reference["training"],
    )
    candidate = deepcopy(reference)
    candidate["correction_head"] = [v.tolist() for v in params]
    scores = {}
    diagnostics["weighted_train_rmse"] = diagnostics["train_rmse"]
    for name, key in (("fit", "train"), ("holdout", "holdout")):
        scores[name], diagnostics[key + "_rmse"] = evaluate(candidate, parts[name], morph)
    candidate["correction_diagnostics"] = diagnostics
    candidate["fit_identity"]["correction_loss"] = dict(
        rule=rule,
        unweighted_sha256=reference["sha256"],
        optimization_mass=int(len(ids)),
        distinct_rows=int(len(x)),
        active_rows=int(changed.sum()),
        before=before,
        after=scores,
    )
    candidate.pop("sha256")
    candidate["sha256"] = content_hash(candidate)
    return pc.verify_policy(candidate, cfg=CFG), scores


def accepts_screen(before, after):
    """A loss screen only. A pass never approves a controller for deployment."""
    a, b = before["holdout"], after["holdout"]
    check(all(a[k]["n"] == b[k]["n"] for k in ("all", "changed", "hold")), "unpaired holdout")
    return (
        a["changed"]["n"] > 0
        and a["hold"]["n"] > 0
        and b["changed"]["mse"] < a["changed"]["mse"]
        and b["all"]["mse"] <= a["all"]["mse"]
    )
