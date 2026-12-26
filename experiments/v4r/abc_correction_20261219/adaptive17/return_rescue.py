"""A full-step alternative to uniform shrinkage, chosen on paired fit flights only."""
import re
from copy import deepcopy

from . import return_actor, return_memory, return_panel
from .contract import c, check, digest, pc

HEADS = ("plan", "correction")
ARMS = ("protected", "fresh")
SPEC = dict(schema="adaptive17/paired-fit-rescue/1", trigger="all rounds with current retests",
            max_flights=len(ARMS)*(return_memory.LIMIT+return_memory.SENTINELS),
            base="unblended hold-selected imitation", loss="fresh only",
            veto="negative on-policy retests as joint constraints with zero loss weight",
            check="all retests plus first two fresh successes, collector references reused",
            rank="no lost hits, return regression, new failure or refusal; fresh must rescue; "
                 "most hits then mean G then protected; carry collector when both fail",
            fallback="active: never select untested imitation, still require paired screen and admission")


def weights(raw, model, examples, n):
    """Fresh gradients and constraints are separate. No retest contributes objective mass."""
    check(type(n) is int and 0 <= n <= len(examples) and set(raw) == set(HEADS),
          "invalid fresh slice")
    check({e["case_id"] for e in examples[:n]}.isdisjoint(e["case_id"] for e in examples[n:])
          and all(e.get("split","fit")=="fit" for e in examples), "invalid fit partition")
    out, updates = {}, {}
    for head in HEADS:
        first = head == "plan"
        pairs = [e for e in examples[:n] if (e["index"] == 0) == first]
        negative = [e for e in examples[n:] if (e["index"] == 0) == first and e["advantage"] < 0]
        out[head], updates[head] = return_actor.improve(
            head, raw[head], *pc.feature_scale(model, initial=first), pairs, veto_only=negative)
    return out, updates


def challenger(protected, diag, batch, history):
    from . import return_learning
    pc.verify_policy(protected, cfg=c.CFG)
    raw = diag["raw_imitation_heads"]
    identity = protected["fit_identity"]
    examples, n = batch["examples"], batch["summary"]["trainable"]
    check(protected["sha256"] == diag["policy"] and identity == diag["identity"]
          and identity["retention"] == digest(diag["retention"])
          and diag["retention"]["raw"] == digest(raw)
          and identity["return_learning"]["examples"] == digest(examples)
          and identity["return_learning"]["receipts"][-1] == batch["evidence"]
          and identity["return_learning"]["lineage"]["collector"] == batch["actor"],
          "foreign rescue candidate")
    alternative = deepcopy(protected)
    del alternative["sha256"]
    meta = alternative["fit_identity"]
    del meta["retention"]
    meta["rescue"] = dict(spec=digest(SPEC), protected=protected["sha256"], raw=digest(raw),
                          fresh=digest(examples[:n]), retests=digest(examples[n:]))
    heads, updates = weights(raw, protected, examples, n)
    for h in HEADS:
        alternative[h+"_head"] = heads[h]
        updates[h]["fit_probes"] = return_learning.effect(
            h, raw[h], heads[h], *pc.feature_scale(protected, initial=h=="plan"),
            history, identity["generation"])
    alternative["return_updates"] = updates
    alternative["sha256"] = digest(alternative)
    return pc.verify_policy(alternative, cfg=c.CFG)


def manifest(batch):
    bank = batch["memory"]
    check(digest(bank) == batch["summary"]["memory"]["sha256"], "changed rescue manifest")
    return [dict(case=item["case"], kind=kind, collector=item["collector"], reference=item["reference"])
            for kind in ("rows", "sentinels") for item in bank[kind]]


def _as_row(key, result):
    return_memory._check_reference(result, result["hit"], result["G"])
    return dict(result, case_id=key, failed=result["failure_category"] in return_panel.FAILURES)


def compress(points, models, raw):
    from .return_batch import OUTCOME_FIELDS
    check(set(models)==set(raw)==set(ARMS), "incomplete rescue arms")
    records = {}
    for name, arm in raw.items():
        records[name] = []
        for point, row in zip(points, arm, strict=True):
            case = point["case"]
            check(row["case_id"] == case["case_id"] and row["scenario_id"] == case["scenario_id"]
                  and row["seed"] == case["scenario"]["seed"] and row["level"] == "L2"
                  and row["target_range_km"] == case["target"]["range_km"]
                  and row["target_speed_mps"] == case["target"]["speed_mps"]
                  and row["controller"]["policy_sha256"] == models[name]
                  and row.get("method", c.NET) == c.NET and "teacher_sha256" not in row["controller"]
                  and row["failed"] is (row["failure_category"] in return_panel.FAILURES),
                  "unpaired rescue flight")
            records[name].append(dict(case_id=row["case_id"], actor=models[name],
                                      result={k:row[k] for k in OUTCOME_FIELDS}))
    return records


def decide(points, models, rows, collector, receipt, updates, evidence):
    check(set(rows)==set(models)==set(ARMS) and len({collector,*models.values()})==3
          and all(isinstance(h,str) and re.fullmatch("[0-9a-f]{64}", h)
                  for h in (collector, receipt, evidence, *models.values())), "rescue identities")
    reference, ids = [], set()
    retests = sum(p["kind"]=="rows" for p in points)
    check(0 < retests <= return_memory.LIMIT and len(points)-retests <= return_memory.SENTINELS,
          "invalid rescue denominator")
    for i,p in enumerate(points):
        case, ref = p["case"], p["reference"]
        key, seed = case["case_id"], case["scenario"]["seed"]
        check(p["collector"] == collector and key not in ids and case["split"] == "fit"
              and key == case["target_id"] == case["target"]["name"] == f"cv17_fit_{seed}_0"
              and case["scenario_id"] == f"L2_{seed}" and case["stream"] == c.SEED and case["slot"] == 0
              and case["scenario"] == c.asdict(c.scenario("L2",seed,c.CFG))
              and ((i < retests and p["kind"]=="rows") or
                   (i >= retests and p["kind"]=="sentinels" and ref["hit"])),
              "invalid fit rescue reference")
        ids.add(key)
        reference.append(_as_row(key,ref))
    outcomes, scores = {}, {}
    for name in ARMS:
        arm = []
        for ref, entry in zip(reference, rows[name], strict=True):
            check(entry["actor"] == models[name] and entry["case_id"] == ref["case_id"],
                  "rescue row mismatch")
            arm.append(_as_row(ref["case_id"],entry["result"]))
        comparison = return_panel.paired_result(reference, arm, digest(points))
        verdict = {k:comparison[k] for k in ("lost_ids","rescued_ids","reasons")}
        verdict["mean_G"] = comparison["candidate_metrics"]["mean_G"]
        if name == "fresh" and not verdict["rescued_ids"]:
            verdict["reasons"].append("NO_RESCUE")
        outcomes[name] = verdict
        if not verdict["reasons"]:
            scores[name] = (len(verdict["rescued_ids"]), verdict["mean_G"], name=="protected")
    return dict(models, collector=collector, chosen=max(scores,key=scores.get,default="collector"),
                points=points, rows=rows, outcomes=outcomes, receipt=receipt, updates=updates,
                evidence=evidence, flights=len(points)*len(models), spec=digest(SPEC))


def validate(event):
    record = event["returns"]
    count = record["summary"].get("memory",{}).get("references",0)
    challenge = event.get("challenge")
    if not count:
        check(challenge is None, "unexpected challenge")
        return None
    check(isinstance(challenge,dict), "missing rescue ledger")
    replay = decide(challenge["points"], {k:challenge[k] for k in ARMS}, challenge["rows"],
                    event["collector"], challenge["receipt"],challenge["updates"],record["evidence"])
    role = "fresh" if replay["chosen"]=="fresh" else "protected"
    check(sum(p["kind"]=="rows" for p in replay["points"]) == count
          and digest(challenge) == digest(replay) and replay[role] == event["screen"]["proposal"],
          "changed fit rescue decision")
    return replay["chosen"]
