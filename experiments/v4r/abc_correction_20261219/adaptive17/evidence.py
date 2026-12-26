"""Verify independent-panel rows against the sealed cases and frozen controllers.

No simulator calls or model selection. The worker separately checks entire trajectories.
"""
import re

from . import space
from .contract import HIST, c, cases, check
from .arm import FIXED, MORPH
from target_rl.v4r import paired_evidence as audit
from target_rl.v4r.validation import InvalidScientificOutcome


def _policies(frozen):
    models = frozen["models"]
    required = {"bc", "dagger", *HIST}
    allowed = (required,) if space.CENTER_ONLY else (required, required | {"ars"})
    check(isinstance(models, dict) and set(models) in allowed,
          "missing or unexpected frozen method")
    check(all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in models.values()),
          "invalid frozen model SHA-256")
    check(all(models[k] == value for k, value in HIST.items()), "wrong historical weights")
    check(frozen["applied"] == models.get("ars", models["dagger"]), "wrong deployed policy")
    check(frozen["teacher_sha"] == c.teacher_model()["sha256"], "wrong frozen teacher")
    return models


def _controller(row, method, frozen):
    ctrl = row["controller"]
    teacher = method == "teacher"
    kind = c.LABEL if teacher else c.NET
    n = row["evidence_stats"]["attempted_steps"]
    check(1 <= n <= 400 and type(ctrl["cycles"]) is int and ctrl["cycles"] == (n + 15) // 16,
          "inconsistent controller clock")
    check(row["method"] == ctrl["kind"] == kind and ctrl["geometry"] == (c.LOCK if FIXED else None)
          and ctrl["morph"] is MORPH and ctrl["certifier_q_margin"] == c.Q
          and (not FIXED or row["n_switches"] == 0),
          "wrong controller for " + method)
    if teacher:
        check(ctrl["teacher_sha256"] == frozen["teacher_sha"] and "policy_sha256" not in ctrl
              and "inference_wall_s" not in ctrl and type(ctrl["predictions"]) is int
              and ctrl["predictions"] >= 0 and type(ctrl["teacher_cycles"]) is int
              and ctrl["teacher_cycles"] == ctrl["cycles"] and audit.number(ctrl["teacher_s"])
              and ctrl["teacher_s"] == ctrl["optimization_wall_s"], "wrong teacher evidence")
    else:
        check(ctrl["policy_sha256"] == frozen["models"][method] and "inference_wall_s" in ctrl
              and not {"teacher_sha256", "teacher_s", "teacher_cycles", "optimization_wall_s",
                       "predictions"}.intersection(ctrl), "wrong policy evidence for " + method)


def _row(row, case, method, frozen, limits):
    # Recompute errors, hit, reward and termination from the sealed task. The shared
    # validator also checks executed margins, certificate counts and nonfinite values.
    audit.check_row(row, case, c.CFG, *limits)
    check(row["case_id"] == case["case_id"] and row["level"] == "L2"
          and row["seed"] == case["scenario"]["seed"] and row["target"] == case["target"]["name"]
          and row["target_range_km"] == case["target"]["range_km"]
          and row["target_speed_mps"] == case["target"]["speed_mps"], "wrong case or target")
    # Legacy compact records can omit these fields. Adaptive17 always saves them.
    check(row["failed"] is row["total_failure"] and row["numerical_failure"] is False
          and row["exception"] is None and type(row["aerodynamic_domain_exit"]) is bool
          and row["G_end"] == row["G"] and row["dD"] == row["dD_km"]
          and row["dV"] == row["dV_mps"], "missing or inconsistent terminal evidence")
    stats = row["evidence_stats"]
    # A refusal before the first committed step has no realized margin.
    # A truth violation terminates the flight at its first violating step.
    check("attempted_certificates" in stats and "certificate_passes" in stats
          and row["n_switches"] <= stats["committed_steps"]
          and stats["actual_truth_violation_steps"] == int(row["physical_violation"])
          and (stats["committed_steps"] or row["min_margin"] == 1e9),
          "inconsistent execution counts")
    check(row["t_end"] == 3 * stats["committed_steps"] and stats["channels"] == row["channels"]
          and stats["oracle_attempts"] == stats["oracle_accepted"] == 0
          and stats["oracle_solver_calls"] == {"pre": 0, "post": 0}
          and "TRUE_DUAL_OCP_ON_DEMAND" not in row["channels"], "wrong execution contract")
    violated = sorted(k for k, v in stats["minimum_margins"].items() if v < -1e-7)
    check(violated == row["violated_constraints"] and bool(violated) is row["physical_violation"],
          "contradictory constraint evidence")
    # The general validator accepts legacy reason prefixes. Match the exact
    # restrictions of the current archive worker, including refusals before commit.
    category, reason = row["failure_category"], row["reason"]
    if category == "PHYSICAL_CONSTRAINT_VIOLATION":
        check(reason == "TRUTH_VIOLATION", "wrong physical failure reason")
    if category == "AERODYNAMIC_MODEL_DOMAIN_EXIT":
        check(reason == "OUT_OF_DOMAIN:DomainExit", "wrong domain exit reason")
    if category == "EXECUTION_REJECTED":
        check(reason.startswith("EXECUTION_REFUSED:"), "wrong execution refusal reason")
    _controller(row, method, frozen)


def validate_final(records, panel, frozen):
    """Reject incomplete, mislabeled or inconsistent results. Return model aliases."""
    try:
        models = _policies(frozen)
        expected = cases(space.independent(), 0, "final")
        check(c.encode(panel) == c.encode(expected) and c.sha(c.encode(panel)) == frozen["original_independent_sha"],
              "independent panel drift")
        indexed = {p["case"]["scenario"]["seed"]: p for p in expected}
        methods = {"teacher", *models}
        check(len(records) == len(indexed) * len(methods), "missing or extra independent records")
        limits = audit.validate_paired_config(c.CFG)
        seen = set()
        for item in records:
            method, case = item["method"], item["case"]
            seed = case["scenario"]["seed"]
            check(method in methods and type(seed) is int and seed in indexed
                  and (method, seed) not in seen, "unexpected or repeated final case")
            point = indexed[seed]
            check(item["cell"] == point["cell"] and c.encode(case) == c.encode(point["case"]),
                  "independent case drift")
            _row(item["row"], point["case"], method, frozen, limits)
            seen.add((method, seed))
        # A rejected update can leave two stages pointing at the same model.
        # Keep both denominators but explicitly identify redundant comparisons.
        first, aliases = {}, {}
        for name in (*HIST, "bc", "dagger", "ars"):
            if name in models:
                original = first.setdefault(models[name], name)
                if name != original:
                    aliases[name] = original
        return aliases
    except (KeyError, TypeError, AttributeError, OverflowError, InvalidScientificOutcome) as exc:
        raise ValueError(f"invalid independent evidence: {exc}") from exc
