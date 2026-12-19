"""Project validated DAgger visits onto distinct training rows, without changing evidence."""

from collections import Counter
import hashlib
import numpy as np

from target_rl.v4r import policy_control as pc
from . import dual
from .contract import check, content_hash


class Projection:
    """One unit of mass for each exact (case, cycle, input, raw, executable, status).

    The raw visits and their indices are never mutated. First rows are needed to
    represent even a partial flight to the stock fitter. Its first-label ledger
    zero-weights repeated first rows for both normalization and regression.
    """

    def __init__(self, samples, keys, groups, statuses, targets, held, rounds):
        self.samples, self.keys, self.groups = [], [], []
        self.statuses, self.targets = [], []
        self.indices = [dict(flights=[]) for _ in range(rounds)]
        self.signature = pc.initial_ledger(samples, keys, groups, statuses, targets, held)[1]
        seen, first, visits = set(), set(), set()
        ledger = hashlib.sha256()
        counts = {f: Counter() for f in ("fit", "holdout")}
        effective = []
        for (name, obs, raw), key, group, status, target in zip(
            samples, keys, groups, statuses, targets, strict=True
        ):
            prefix, suffix = name.split("_", 1)
            i = int(prefix[1:])
            check(
                name == f"r{i}_{key}"
                and 0 <= i < rounds
                and name not in visits
                and group == key.rsplit("_", 1)[0],
                "invalid or duplicate visit identity",
            )
            visits.add(name)
            check(
                len(obs) == len(raw) == len(status) == len(target)
                and len(obs) >= 2
                and set(status) <= pc.LABEL_STATUSES
                and obs.shape[1:] == (pc.OBS_DIM,)
                and raw.shape[1:] == target.shape[1:] == (6,)
                and all(np.isfinite(a).all() for a in (obs, raw, target)),
                "invalid projection input",
            )
            fold = "holdout" if group in held else "fit"
            c = counts[fold]
            c["visits"] += 1
            c["rows"] += len(status)
            repeated = key in first
            keep = [0]
            for j, label in enumerate(status):
                if label not in pc.TRAINABLE_LABEL_STATUSES:
                    c["ineligible"] += 1
                    if j:
                        keep.append(j)
                    continue
                if j == 0:
                    c["repeat_initial" if repeated else "initial"] += 1
                    continue
                # Only equal keys, decision indices AND bit-identical validated
                # numeric training content merge. Never use rounded state bins.
                digest = hashlib.sha256(str(label).encode("ascii"))
                for v in (obs[j], raw[j], target[j]):
                    digest.update(np.asarray(v, dtype="<f8").tobytes())
                token = (key, j, digest.digest())
                if token in seen:
                    c["repeat_correction"] += 1
                    continue
                seen.add(token)
                c["correction"] += 1
                keep.append(j)
            first.add(key)
            if len(keep) == 1:
                check(repeated, "first complete visit cannot lose all corrections")
                c["dropped_copies"] += 1
            else:
                self.samples.append((name, obs[keep], raw[keep]))
                self.keys.append(key)
                self.groups.append(group)
                self.statuses.append(status[keep])
                self.targets.append(target[keep])
                self.indices[i]["flights"].append(
                    dict(
                        case=key,
                        n_plans=len(keep),
                        label_status_counts=dict(Counter(status[keep].tolist())),
                    )
                )
            ledger.update(bytes.fromhex(content_hash([name, fold, keep, repeated])))
            if i == rounds - 1 and fold == "fit":
                effective.append(
                    int(not repeated and status[0] in pc.TRAINABLE_LABEL_STATUSES)
                    + sum(status[j] in pc.TRAINABLE_LABEL_STATUSES for j in keep[1:])
                )
        _, signature, self.first_counts = pc.initial_ledger(
            self.samples, self.keys, self.groups, self.statuses, self.targets, held
        )
        check(signature == self.signature, "projection changed initial evidence")
        for fold, c in counts.items():
            check(
                sum(
                    c[k]
                    for k in (
                        "initial",
                        "repeat_initial",
                        "correction",
                        "repeat_correction",
                        "ineligible",
                    )
                )
                == c["rows"],
                "projection lost a row",
            )
            c["effective"] = c["initial"] + c["correction"]
        self.ledger = dict(
            rule="exact_case_cycle_v1",
            assignment_sha256=ledger.hexdigest(),
            folds={k: dict(c) for k, c in counts.items()},
            new_fit_labels=sum(effective),
        )

    def verify(self, model):
        counts = pc.policy_fit_counts(dual.primary(model), self.indices)
        w = model.get("first_weighting")
        if w is not None:
            check(w == self.first_counts, "initial weighting drift")
        for fold, name in (("fit", "train"), ("holdout", "holdout")):
            c = self.ledger["folds"][fold]
            initial = w["effective_" + name] if w else model["label_training"][name + "_plan_labels"]
            check(
                initial == c.get("initial", 0)
                and model["label_training"][name + "_correction_labels"] == c.get("correction", 0),
                "effective training weight mismatch",
            )
        return counts


def behavior_id(policy):
    """Scheduling only. Not a license to synthesize a flight or reuse a result."""
    if policy is None:
        return "teacher"
    fields = (
        "plan_head",
        "correction_head",
        "bounds",
        "delta",
        "phases",
        "cycle_s",
        "certifier_q_margin",
    )
    scale = lambda first: [
        np.asarray(x).tolist() for x in pc.feature_scale(dual.primary(policy), initial=first)
    ]
    active = {k: policy[k] for k in fields}
    if dual.is_dual(policy):
        active["extra_head"] = policy["dual"]["head"]
        active["alpha"] = policy["dual"]["protocol"]["alpha"]
    if policy["fit_identity"].get("geometry_lock") is not None:
        # actors.Student.plan forces the last three outputs to zero after every
        # forward pass. Never alter the actual checkpoint or its SHA-256.
        for key in ("plan_head", "correction_head", "extra_head"):
            if key not in active:
                continue
            x = active[key]
            active[key] = [*x[:-2], np.asarray(x[-2])[:, :3].tolist(), x[-1][:3]]
    return content_hash(
        dict(
            active=active,
            geometry=policy["fit_identity"].get("geometry_lock"),
            drag=policy["drag_model"]["sha256"],
            plan_scale=scale(True),
            correction_scale=scale(False),
        )
    )


def would_repeat(history, next_model, next_panel):
    actor = behavior_id(next_model)
    return any(r["collector_behavior"] == actor and r["cases_sha256"] == next_panel for r in history)
