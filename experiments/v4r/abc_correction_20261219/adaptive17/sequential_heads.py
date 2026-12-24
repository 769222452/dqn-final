"""Frozen BC / rejected generation-12 head contrasts, for diagnosis only.

Callers pin the source pair against the archived fit receipts. No policy here
is selected on its evaluation, and no data are recollected when swapping heads.
"""
import re
from copy import deepcopy

from . import learn, space
from .contract import c, check, digest, pc

_COMMON = ("schema", "seed", "hidden", "bounds", "delta", "phases", "cycle_s",
           "certifier_q_margin", "drag_model", "obs_mean", "obs_std")


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _source(policy, parent, generation):
    pc.verify_policy(policy, cfg=c.CFG)
    fit = policy.get("fit_identity")
    check(isinstance(fit, dict) and _sha(fit.get("experiment")), "missing source experiment")
    data = fit.get("plan_data")
    check(isinstance(data, list) and len(data) == generation+1 and all(map(_sha, data)),
          "invalid plan history")
    held = policy.get("holdout_scenarios")
    check(isinstance(held, list) and held, "missing holdout identity")
    teacher = c.teacher_model()
    identity = dict(experiment=fit["experiment"], generation=generation,
                    parent=parent["sha256"] if parent else None, variant="adaptive17",
                    arm="morph", fit_seed=17, teacher=teacher["sha256"],
                    learn_sha256=digest(learn.SPEC), plan_data=data, repeated_scenarios=True,
                    holdout_sha256=digest(held),
                    scaler_sha256=digest([policy["obs_mean"], policy["obs_std"]]),
                    label_contract=dict(schema=pc.LABEL_CONTRACT,
                                        fit_mode="use_validated_executable_training_targets"))
    check(digest(fit) == digest(identity), "incompatible source lineage or scaler")
    training = dict(learn.SPEC["optimizer"], **learn.SPEC["dagger" if generation else "bc"])
    check(policy["schema"] == pc.STATUS_SCHEMA and policy.get("seed") == learn.SPEC["seed"] == 17
          and policy.get("training") == training and policy.get("certifier_q_margin") == c.Q
          and policy["drag_model"] == teacher, "incompatible source configuration")
    for index, head in enumerate(learn.HEADS):
        diag = policy.get(head+"_diagnostics")
        check(isinstance(diag, dict) and diag.get("seed") == [17+index, generation]
              and _sha(diag.get("initialized_from")), "invalid head diagnostics")
        if parent:
            check(diag["initialized_from"] == digest(parent[head+"_head"]),
                  "head not initialized from BC")
    return fit


def heads(bc, old12, experiment):
    """Return the two original policies and two independently hashed transplants."""
    check(space.CENTER_ONLY and _sha(experiment), "expected a center diagnostic identity")
    first = _source(bc, None, 0)
    last = _source(old12, bc, 12)
    check(first["experiment"] == last["experiment"] != experiment
          and last["plan_data"][:1] == first["plan_data"], "inconsistent source experiment or history")
    check(all(digest(bc[k]) == digest(old12[k]) for k in _COMMON),
          "inference contract or normalization changed")

    result = dict(bc=bc, old12=old12)
    for changed in learn.HEADS:
        role = changed+"_only"
        # Only transfer inference fields. Stale fit counts or a generation
        # number would make the diagnostic look like a trained student.
        policy = {k: deepcopy(bc[k]) for k in _COMMON}
        policy["label_training"] = {k: deepcopy(bc["label_training"][k])
                                    for k in ("schema", "excluded_statuses")}
        sources = {}
        for head in learn.HEADS:
            src = old12 if head == changed else bc
            policy[head+"_head"] = deepcopy(src[head+"_head"])
            sources[head] = src["sha256"]
        policy["fit_identity"] = dict(
            variant="adaptive17_head_diagnostic", diagnostic_only=True, role=role,
            experiment=experiment, source_experiment=first["experiment"], head_sources=sources,
            arm="morph", fit_seed=17, teacher=first["teacher"], scaler_sha256=first["scaler_sha256"])
        policy["sha256"] = digest(policy)
        result[role] = pc.verify_policy(policy, cfg=c.CFG)
    check(len({p["sha256"] for p in result.values()}) == 4, "duplicate diagnostic identity")
    return result
