"""An explicit opt-in two-head correction. Never pass a dual file to the stock controller."""

from copy import deepcopy
import numpy as np

from experiments.v4r.paired_admission_20261216.actors import Student
from target_rl.v4r import policy_control as pc
from . import correction as cr
from .contract import CFG, check, content_hash

SCHEMA = "v4r-abc-dual-correction/1"
RULE = dict(
    name=SCHEMA,
    alpha=0.5,
    fit=cr.protocol(cr.CHANGED),
    screen="internal changed MSE lower and all MSE no higher",
    unchanged_admission=True,
)


def is_dual(model):
    return model is not None and model.get("schema") == SCHEMA


def primary(model):
    if not is_dual(model):
        return model
    data = model.copy()
    info = data.pop("dual")
    data.update(schema=info["primary_schema"], sha256=info["primary_sha256"])
    return data


def verify(model):
    if not is_dual(model):
        check("dual" not in model, "unregistered extra correction")
        return pc.verify_policy(model, cfg=CFG)
    check(
        model.get("sha256") == content_hash({k: v for k, v in model.items() if k != "sha256"}),
        "invalid dual checkpoint digest",
    )
    base = pc.verify_policy(primary(model), cfg=CFG)
    info = model["dual"]
    check(
        info["protocol"] == RULE and cr.accepts_screen(info["before"], info["after"]),
        "unqualified correction",
    )
    alt = dict(
        base,
        correction_head=info["head"],
        correction_diagnostics=info["diagnostics"],
        fit_identity=dict(base["fit_identity"], correction_loss=info["loss"]),
        sha256=info["auxiliary_sha256"],
    )
    pc.verify_policy(alt, cfg=CFG)
    loss = info["loss"]
    check(
        loss["unweighted_sha256"] == base["sha256"]
        and loss["rule"] == RULE["fit"]
        and loss["before"] == info["before"],
        "incompatible auxiliary correction",
    )
    train = base["label_training"]
    for fold, name in (("fit", "train"), ("holdout", "holdout")):
        count = train[name + "_correction_labels"]
        for scope in (info["before"], info["after"], loss["after"]):
            groups = scope[fold]
            check(
                groups["all"]["n"] == count == groups["changed"]["n"] + groups["hold"]["n"]
                and groups["changed"]["n"] == info["before"][fold]["changed"]["n"],
                "correction denominator changed",
            )
    check(
        loss["active_rows"] == loss["before"]["fit"]["changed"]["n"]
        and loss["distinct_rows"] == train["train_correction_labels"]
        and loss["optimization_mass"] == loss["active_rows"] + loss["distinct_rows"],
        "wrong correction weights",
    )
    return model


def probability(model, head, x):
    base = primary(model)
    mean, std = pc.feature_scale(base, initial=head == "plan_head")
    z = (x - mean) / std

    def output(layers):
        raw = pc.forward([np.asarray(v) for v in layers], z)[0]
        return 1.0 / (1.0 + np.exp(-raw))

    first = output(base[head])
    if head == "plan_head" or not is_dual(model):
        return first
    return 0.5 * (first + output(model["dual"]["head"]))


def scores(model, parts, morph):
    out, rmse = {}, {}
    for name, (x, y, changed) in parts.items():
        residual = probability(model, "correction_head", x) - y
        check(np.isfinite(residual).all(), "nonfinite correction")
        err = np.mean(residual[:, : 6 if morph else 3] ** 2, axis=1)
        out[name] = {}
        for group, idx in (("all", np.ones_like(changed)), ("changed", changed), ("hold", ~changed)):
            out[name][group] = dict(n=int(idx.sum()), mse=float(err[idx].mean()) if idx.any() else None)
        rmse["train_rmse" if name == "fit" else "holdout_rmse"] = np.sqrt(
            (residual**2).mean(axis=0)
        ).tolist()
    return out, rmse


def combine(base, alternative, parts, morph):
    verify(base)
    verify(alternative)
    loss = alternative["fit_identity"]["correction_loss"]
    check(
        loss["rule"] == RULE["fit"] and loss["unweighted_sha256"] == base["sha256"],
        "different fitting source",
    )
    check((base["fit_identity"].get("geometry_lock") is None) == morph, "wrong geometry permissions")
    restored = dict(
        alternative,
        correction_head=base["correction_head"],
        correction_diagnostics=base["correction_diagnostics"],
        fit_identity={k: v for k, v in alternative["fit_identity"].items() if k != "correction_loss"},
        sha256=base["sha256"],
    )
    check(restored == base, "auxiliary changed a non-correction component")
    before, _ = scores(base, parts, morph)
    check(before == loss["before"], "changed correction validation data")
    check(scores(alternative, parts, morph)[0] == loss["after"], "wrong auxiliary diagnostics")
    info = dict(
        protocol=deepcopy(RULE),
        primary_schema=base["schema"],
        primary_sha256=base["sha256"],
        auxiliary_sha256=alternative["sha256"],
        head=alternative["correction_head"],
        diagnostics=alternative["correction_diagnostics"],
        loss=loss,
        before=before,
    )
    proposal = dict(base, schema=SCHEMA, dual=info)
    after, rmse = scores(proposal, parts, morph)
    info.update(after=after, rmse=rmse)
    passed = cr.accepts_screen(before, after)
    note = dict(
        protocol=RULE,
        reference=base["sha256"],
        auxiliary=alternative["sha256"],
        before=before,
        after=after,
        passed=passed,
    )
    if not passed:
        return base, note
    proposal.pop("sha256")
    proposal["sha256"] = content_hash(proposal)
    return verify(proposal), note


class DualStudent(Student):
    """Evaluate both on the same observation, then apply the original clip and actuator logic."""

    def __init__(self, env, policy):
        verify(policy)
        check(is_dual(policy), "expected a dual checkpoint")
        super().__init__(env, primary(policy))
        self.extra = [np.asarray(x, dtype=float) for x in policy["dual"]["head"]]

    def plan(self, env):
        if self.u is None:
            return super().plan(env)
        check(
            self.morph is env.morph and (self.morph or (self.u[3:] == 0).all()),
            "mode or retained geometry changed",
        )
        obs = ((pc.observe(env, self.learned, self.u) - self.mean) / self.std)[None, :]

        def delta(head):
            return pc.squash(pc.forward(head, obs)[0][0], -self.delta, self.delta)

        step = 0.5 * (delta(self.heads[1]) + delta(self.extra))
        plan = np.clip(self.u + step, self.lo, self.hi)
        check(np.isfinite(plan).all(), "nonfinite correction")
        if not self.morph:
            plan[3:] = 0.0
        return plan
