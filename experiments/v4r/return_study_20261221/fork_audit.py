"""Independent readback of paired certified forks. No flight or model fitting."""
import argparse
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path

import fork_run as m
from fork_run import fc
from fork_summary import summarize
from return_study.records import load, require, unpack, encode, digest, put
from return_study.diagnose import csvfile


def untimed(q):
    q = dict(q)
    if q.get("prediction") is not None:
        q["prediction"] = {k: v for k, v in q["prediction"].items() if k != "wall_s"}
    return q


def replay(cid, parent, b0, b1):
    """The stored prefix stops after the 792 s request but before its physical step."""
    row = dict(case_id=cid, reached600=b0["reached"], reached792=b1["reached"])
    for k in ("requests", "plans", "steps", "transactions", "execution"):
        first = last = None
        if b0["reached"]:
            def trace(data):
                return list(map(untimed, data[k])) if k == "requests" else data[k]
            x, y = trace(b0), trace(parent)
            first = encode(x[:len(y)]) == encode(y)
            if b1["reached"]:
                last = encode(x) == encode(trace(b1))
        row["prefix_"+k] = first
        row["end_"+k] = last
    keys = ("failure_category", "reason", "hit", "G", "dD_km", "dV_mps", "t_end", "min_margin")
    other = b1 if b1["reached"] else parent
    row["same_outcome"] = (all(b0["row"][k] == other["row"][k] for k in keys)
                           if b0["reached"] else None)
    row["drift"] = any(v is False for k, v in row.items()
                       if k.startswith(("prefix_", "end_", "same_")))
    return row


def applied(x, t):
    steps = []
    for e, tx in zip(x["execution"], x["transactions"], strict=True):
        require(e["t"] == tx["t"], "step time inconsistent")
        if e["t"] >= t and e["committed"]:
            steps.append((e["t"], e["certified_index"], e["certified_cl"], e["source"], e["target"],
                          tx["fraction_start"], tx["fraction_end"], tx["transition_started"],
                          tx["transition_locked"], tx["executed_CL_mean"]))
    return steps


def first(u, v):
    for a, b in zip_longest(u, v):
        if a != b:
            return min(z[0] for z in (a, b) if z is not None)
    return None


def compare(r, x, b):
    t = r["t"]
    data = dict(case_id=r["case_id"], t=t, arm=r["arm"], reached=x["reached"],
                anchor=r["anchor"], outcome=r["failure_category"], hit=r["hit"])
    fields = ("changed_requests", "lift_edits", "drag_edits", "first_request_s",
              "first_applied_s", "first_state_s", "shared_step_change_s", "same_applied_48",
              "same_applied", "same_states", "execution_sha", "window_sha", "fewer_steps",
              "distinct_first_probes", "control_drift", "first_cl_difference_s", "first_shape_difference_s")
    data.update(dict.fromkeys(fields))
    if not x["reached"]:
        return data
    def req(z):
        return [(q["t"], q["action"]) for q in z["requests"] if q["t"] >= t]
    def state(z):
        return [s[:6] for s in z["steps"] if s[0] >= t]
    u, v = applied(b, t), applied(x, t)
    q = [q for q in x["requests"] if "fork" in q]
    dr = first(req(b), req(x))
    ds = first(state(b), state(x))
    da = first(u, v)
    n = min(len(u), len(v))
    window = [a for a in v if a[0] < t+48]
    def diff(lo, hi):
        return next((a[0] for a, z in zip(u[:n], v[:n], strict=True) if a[lo:hi] != z[lo:hi]), None)
    data.update(changed_requests=r["edits"],
        lift_edits=sum(j["fork"]["reference"]//6 != j["action"]//6 for j in q),
        drag_edits=sum(j["fork"]["reference"]%6 != j["action"]%6 for j in q),
        first_request_s=dr, first_applied_s=da, first_state_s=ds,
        shared_step_change_s=diff(1, 10), first_cl_difference_s=diff(1, 3), first_shape_difference_s=diff(3, 9),
        same_applied_48=window == [a for a in u if a[0] < t+48],
        same_applied=u == v, same_states=state(x) == state(b),
        execution_sha=digest(v), window_sha=digest(window), fewer_steps=len(v) < len(u),
        distinct_first_probes=len(set(q[0]["fork"]["order"])) if q else None,
        control_drift=any(z is not None and (dr is None or z < dr) for z in (da, ds)))
    return data


def audit_logs(p, ledger):
    desired = {(r["case_id"], r.get("t"), r.get("arm", "prefix")): r
               for k in ("rows", "parents") for r in ledger[k]}
    timing = {}
    for mode in ("fly", "verify"):
        log = [unpack(x) for x in (p/(mode+".jsonl")).read_bytes().splitlines()]
        require(len(log) == len(desired) == 104, "wrong event count")
        seen = set()
        for ev in log:
            key = ev["case_id"], ev["t"], ev["arm"]
            require(ev.get("error") is None and ev["verify"] is (mode == "verify")
                    and ev["cached"] is (mode == "verify") and key in desired and key not in seen
                    and encode(ev["row"]) == encode(desired[key]), "log mismatch")
            seen.add(key)
        timing[mode] = dict(workers=len({x["pid"] for x in log}), first=log[0]["timestamp"],
                            last=log[-1]["timestamp"])
    return timing


def forecast_pair(r, x, b):
    """Only up12 changes one high-level action. The nominal continuation still differs."""
    t = r["t"]
    d = dict(case_id=r["case_id"], t=t, reached=x["reached"], interrupted=r["interrupted"],
             original=None, proposed=None, matched=False, long_cost_gain=None, short_mach_gain=None,
             truth_mach_gain=None, delta_G=None, delta_V_end=None, delta_D_end=None)
    if not x["reached"]:
        return d
    q = b["requests"][t//12]
    rec = q["prediction"]
    p = x["requests"][t//12]["action"]
    d.update(original=q["action"], proposed=p, delta_G=x["row"]["G"]-b["row"]["G"])
    if b["row"]["reason"] == x["row"]["reason"] == "END":
        d["delta_V_end"] = x["row"]["V_end"] - b["row"]["V_end"]
        d["delta_D_end"] = x["row"]["range_km"] - b["row"]["range_km"]
    if p == q["action"]:
        return d
    trials = {z["a"]: z for z in rec["trials"]}
    require(rec["trials"][rec["choice"]]["a"] == q["action"], "baseline prediction")
    if p in trials:
        d["matched"] = True
        if trials[p]["valid"] and trials[q["action"]]["valid"]:
            d["long_cost_gain"] = trials[q["action"]]["cost"] - trials[p]["cost"]
        short = {z["a"]: z for z in rec["short"] or []}
        if all(a in short and short[a]["valid"] for a in (p, q["action"])):
            d["short_mach_gain"] = short[p]["margin"] - short[q["action"]]["margin"]
    def margins(y):
        return [z["mach"]["truth"] for z in y["transactions"] if t <= z["t"] < t+96 and z["mach"] is not None]
    ob, ox = margins(b), margins(x)
    if len(ob) == len(ox) == 32:
        d["truth_mach_gain"] = min(ox)-min(ob)
    return d


def trajectory(r, x, b):
    """Separate completed endpoint margins from interrupted runs and report final refusals."""
    t = r["t"]
    d = {k: r[k] for k in ("case_id", "t", "arm", "failure_category", "interrupted", "t_end")}
    d.update(last_denials=None, actual_sha=None, window_sha=None, first_oracle_s=None,
             min_mach_remaining=None, min_altitude_remaining_m=None, valid_trials=None,
             possible_probes=None, attempted_actions=None, delta_G=None, hit_gain=None, hit_loss=None,
             signed_range_slack=None, signed_speed_slack=None)
    times = (600, 792, 840, 960, 1080, 1140, 1170, 1200)
    for u in times:
        for key in ("h_m", "V_mps", "D_km"):
            d[f"{key}_{u}"] = None
    if not r["reached"]:
        return d
    txs = [q for q in x["transactions"] if q["t"] >= t]
    ex = applied(x, t)
    d["actual_sha"] = digest(ex)
    d["window_sha"] = digest([k for k in ex if k[0] < t+48])
    d["first_oracle_s"] = next((q["t"] for q in txs if q["oracle_events"]), None)
    d["valid_trials"] = sum(q["valid"] for q in b["requests"][t//12]["prediction"]["trials"])
    qs = [q for q in x["requests"] if "fork" in q]
    d["possible_probes"] = len(set(qs[0]["fork"]["order"])) if qs else None
    d["attempted_actions"] = len(qs)
    d["min_mach_remaining"] = min((q["mach"]["truth"] for q in txs if q["mach"] is not None), default=None)
    d["min_altitude_remaining_m"] = min((q["altitude"]["truth"] for q in txs
                                         if q["mach"] is not None), default=None)
    if not x["execution"][-1]["committed"]:
        d["last_denials"] = json.dumps(dict(Counter(z for reasons in txs[-1]["reasons"]
                                                  for z in reasons if z is not None)), sort_keys=True)
    d["delta_G"] = r["G"]-b["row"]["G"]
    d["hit_gain"] = r["hit"] and not b["row"]["hit"]
    d["hit_loss"] = b["row"]["hit"] and not r["hit"]
    if r["failure_category"] in ("COMPLETED_HIT", "COMPLETED_MISS"):
        d["signed_range_slack"] = 5-abs(r["dD_km"])
        d["signed_speed_slack"] = 25-abs(r["dV_mps"])
    for step, ex in zip(x["steps"], x["execution"], strict=True):
        if ex["committed"] and step[1] in times:
            u = int(step[1])
            d[f"h_m_{u}"], d[f"V_mps_{u}"], d[f"D_km_{u}"] = step[2], step[3], step[5]/1000.
    return d


def verify(p, out, identity, expected_ledger):
    meta = unpack((p/"identity.json").read_bytes())
    spec = m.check_spec(meta["protocol"])
    done = json.loads((p/"done.json").read_bytes())
    require(identity == digest(meta) == done["identity_sha256"] and done["status"] == "VERIFIED",
            "incomplete run or identity mismatch")
    ledger, sig = load(p/"ledger.json.gz", identity, "ledger")
    require(sig == done["ledger_sha256"] == expected_ledger, "ledger mismatch")
    m.validate_rows(spec, ledger["rows"], ledger["parents"])
    require(len(list(p.glob("flights/*/*.json.gz"))) == 104, "file count")
    timing = audit_logs(p, ledger)
    prefixes = {r["case_id"]: r for r in ledger["parents"]}
    index = {(r["case_id"], r["t"], r["arm"]): r for r in ledger["rows"]}
    replays, controls, predictions, tracks, baselines = [], [], [], [], []
    for c in spec["cases"]:
        cid = c["case_id"]
        folder = p/"flights"/cid
        par, ps = load(folder/"prefix.json.gz", identity, m.prefix_key(c))
        require(encode(prefixes[cid]) == encode(dict(receipt=ps, case_id=cid, snapshots=list(par["snapshots"]),
                                                     wall_s=par["prefix_wall"])), "parent mismatch")
        bases = []
        for t in fc.TIMES:
            for a in fc.ARMS:
                x, sig = load(folder/f"{t}_{a}.json.gz", identity, m.branch_key(c, t, a, ps))
                require(x["reached"] is (str(t) in par["snapshots"]), "reach status")
                if x["reached"]:
                    require(x["anchor"] == digest(par["snapshots"][str(t)]), "anchor")
                    for k, dt in (("steps",3), ("transactions",3), ("execution",3), ("requests",12)):
                        require(x[k][:t//dt] == par[k][:t//dt], "prefix mismatch")
                r = fc.result(c, t, a, x, par, sig)
                require(encode(r) == encode(index[cid, t, a]), "ledger mismatch")
                if a == "base":
                    bases.append(x)
                    if t == 600:
                        baselines.append((r, x))
                else:
                    controls.append(compare(r, x, bases[-1]))
                    if a == "up12":
                        predictions.append(forecast_pair(r, x, bases[-1]))
                tracks.append(trajectory(r, x, bases[-1]))
        replays.append(replay(cid, par, *bases))
    stats = summarize(ledger["rows"], out)
    from fork_endpoints import examples
    examples(ledger["rows"], out)
    from fork_margin_plot import draw
    draw(baselines, out)
    for name, data in (("replay", replays), ("controls", controls), ("single_forecasts", predictions),
                       ("raw_scores", ledger["rows"]), ("prefixes", ledger["parents"]), ("timing_and_margins", tracks)):
        csvfile(out/(name+".csv"), data, list(data[0]))
    put(out/"audit.json", encode(dict(job=done, timing=timing, comparisons=stats,
        replay_drift=[r["case_id"] for r in replays if r["drift"]],
        control_drift=[(r["case_id"], r["t"], r["arm"]) for r in controls if r["control_drift"]])))
    print("verified", len(index), len(controls), len(predictions), len(stats), timing)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("identity")
    ap.add_argument("ledger")
    a = ap.parse_args()
    verify(a.results, a.out, a.identity, a.ledger)
