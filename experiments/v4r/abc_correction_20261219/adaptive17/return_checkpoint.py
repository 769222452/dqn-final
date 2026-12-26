"""Bind the paired OPEN screen to the collector, both checkpoints and the selected data parent."""
from copy import deepcopy
import re

from . import return_panel
from .contract import c, check, digest, pc


def imitation(proposal, diag):
    """Restore both protected imitation heads, retaining all training and return receipts."""
    pc.verify_policy(proposal, cfg=c.CFG)
    check(proposal["sha256"] == diag["policy"] and proposal["fit_identity"] == diag["identity"]
          and proposal["return_updates"] == diag["return_updates"], "screen proposal mismatch")
    baseline = deepcopy(proposal)
    del baseline["sha256"]
    updates = baseline.pop("return_updates")
    for head in ("plan", "correction"):
        before = diag["imitation_heads"][head]
        check(digest(before) == updates[head]["before_sha256"] and
              digest(proposal[head+"_head"]) == updates[head]["after_sha256"],
              "changed screen weights")
        baseline[head+"_head"] = deepcopy(before)
    baseline["sha256"] = digest(baseline)
    return pc.verify_policy(baseline, cfg=c.CFG)


def carry(baseline, collector):
    """Carry the collector's exact weights on this round's ledger when both fits are vetoed."""
    pc.verify_policy(collector, cfg=c.CFG)
    check("return_updates" not in baseline and all(baseline[k] == collector[k] for k in (
        "schema","seed","drag_model","certifier_q_margin","obs_mean","obs_std","delta",
        "bounds","phases","cycle_s")), "incompatible screen fallback")
    model = deepcopy(baseline)
    del model["sha256"]
    model["collector_weights_from"] = collector["sha256"]
    for head in ("plan", "correction"):
        model[head+"_head"] = deepcopy(collector[head+"_head"])
    model["sha256"] = digest(model)
    return pc.verify_policy(model, cfg=c.CFG)


def _compact(row):
    # Retain enough of each validated NET outcome to recompute the screen in reports.
    keys = ("case_id", "scenario_id", "level", "seed", "target_range_km", "target_speed_mps",
            "hit", "G", "failed", "physical_violation", "failure_category", "n_switches", "min_margin")
    return dict({k: row[k] for k in keys}, controller=dict(policy_sha256=row["controller"]["policy_sha256"]))


ROLES = ("collector", "imitation", "proposal")


def decision(points, rows, actors, receipt, carry_sha, *, fit_choice=None):
    check(fit_choice in (None,"collector","protected","fresh"), "unknown rescue choice")
    check(isinstance(rows, dict) and set(rows) == set(actors) == set(ROLES)
          and all(isinstance(k, str) and re.fullmatch("[a-f0-9]{64}", k)
                  for k in (*actors.values(), receipt)) and len(set(actors.values())) == 3
          and len(points) == return_panel.N and all(p["split"] == "screen" for p in points),
          "invalid screen identities")
    vs_imitation = return_panel.assess(points, rows["imitation"], rows["proposal"])
    vs_collector = return_panel.assess(points, rows["collector"], rows["proposal"])
    imitation_check = return_panel.assess(points, rows["collector"], rows["imitation"])
    for role, sha in actors.items():
        check(rows[role][0]["controller"]["policy_sha256"] == sha, "wrong screen actor")
    if fit_choice!="collector" and vs_imitation["passed"] and vs_collector["passed"]:
        choice = "proposal"
    elif fit_choice is None and imitation_check["passed"]:
        choice = "imitation"
    else:
        choice = "collector"
        check(isinstance(carry_sha, str) and re.fullmatch("[a-f0-9]{64}", carry_sha)
              and carry_sha not in actors.values(), "invalid collector carry checkpoint")
    return dict(actors, proposal_vs_imitation=vs_imitation, proposal_vs_collector=vs_collector,
                imitation_vs_collector=imitation_check, passed=choice=="proposal",
                choice=choice, selected=carry_sha if choice=="collector" else actors[choice],
                receipt=receipt, flights=len(actors)*len(points),
                rows={role: [_compact(row) for row in arm] for role, arm in rows.items()})


def validate(event, r):
    from . import return_rescue
    screen = event.get("screen")
    check(isinstance(screen, dict), "missing paired screen")
    expected = decision(return_panel.sample(event["depths"], r), screen.get("rows"),
                        {k: screen.get(k) for k in ROLES}, screen.get("receipt"), event["candidate"],
                        fit_choice=return_rescue.validate(event))
    check(digest(screen) == digest(expected) and event["candidate"] == expected["selected"]
          and event["collector"] == expected["collector"],
          "screen decision or admission candidate drift")
    return screen
