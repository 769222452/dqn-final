"""Seed-17 whole-network BC / DAgger on audited, paired trajectory records.

The collector verifies the full physical trace before retaining row, plans and
labels here. No simulator or acquisition decisions are used by this module.
"""
from collections import Counter, defaultdict
from copy import deepcopy

import center17 as c
from app import center_actors as ca
from .arm import FIXED, MORPH, PAIRED

pc, np, check = c.pc, c.np, c.check
HEADS = ("plan", "correction")
SPLITS = ("fit", "hold")
SPEC = dict(
    schema="adaptive17/learn1", seed=17, hidden=pc.HIDDEN,
    teacher_status=pc.LABEL_CONTRACT, accepted=sorted(pc.TRAINABLE_LABEL_STATUSES),
    evidence="paired teacher hit required; BC teacher visits, DAgger student visits only",
    target="qualified executable absolute plan or delta from actual prior plan",
    duplicate="same L2 field, target, cycle, observation, raw, executable and status counted once",
    weighting="split new/history, then cell, field, visit, distinct eligible labels within head",
    new_mass=0.5, gap_weight=2.0, hold="equal cell/field/visit, no gap or recency bonus",
    scaling="pooled eligible fit observations from BC, frozen for both heads",
    std_floor=0.01, target_std_floor=0.05,
    bc=dict(steps=12000, lr=1e-3), dagger=dict(steps=4000, lr=3e-4),
    optimizer=dict(batch=256, eval_every=200, patience=8, min_delta=1e-7,
                   beta1=.9, beta2=.999, eps=1e-8, l2=1e-5),
)
if FIXED:
    SPEC.update(active_outputs=3, geometry_lock=ca.LOCK,
                fixed_output="mask inactive columns during fit, validation and replay; project w to zero")


def check_arm(policy):
    """Check training permission even on a cached or replayed checkpoint."""
    fit = policy["fit_identity"]
    allowed = (fit["arm"] == "fixed" and fit.get("geometry_lock") == ca.LOCK if FIXED
               else fit["arm"] == "morph" and "geometry_lock" not in fit)
    check(allowed, "policy geometry permission changed")
    if FIXED:
        for key in HEADS:
            kernel, bias = policy[key + "_head"][-2:]
            check(not np.any(np.asarray(kernel)[:, 3:]) and not np.any(np.asarray(bias)[3:]),
                  "inactive fixed output changed")


def _check_flight(d, case, actor):
    r = d["row"]
    c.validate_outcome(r, cfg=c.CFG)
    a, st = r["controller"], r["evidence_stats"]
    target = case["target"]
    check(r["method"] == a["kind"] == ca.LABEL and r["level"] == "L2"
          and r["seed"] == case["scenario"]["seed"] and r["scenario_id"] == case["scenario_id"]
          and r["case_id"] == case["case_id"] and r["target"] == target["name"]
          and r["target_range_km"] == target["range_km"]
          and r["target_speed_mps"] == target["speed_mps"], "training task identity")
    check(a["morph"] is MORPH and a["geometry"] == (ca.LOCK if FIXED else None) and a["certifier_q_margin"] == c.Q
          and a["teacher_sha256"] == c.teacher_model()["sha256"] and a.get("policy_sha256") == actor
          and st["oracle_attempts"] == st["oracle_accepted"] == 0
          and not any(st["oracle_solver_calls"].values()), "training actor or certification changed")
    if FIXED:
        check(r["n_switches"] == 0 and all(not np.any(u[3:]) for _, u in d["plans"]),
              "fixed collector switched or requested morphing")
        for x, raw, target, *_ in d["labels"]:
            check(x[15] == x[22] == 0. and not np.any(x[-3:]) and
                  not np.any(raw[3:]) and not np.any(target[3:]), "nonzero fixed teacher visit")
    check(0 < len(d["labels"]) == a["teacher_cycles"] == a["cycles"] == len(d["plans"])
          == (st["attempted_steps"] + 15) // 16 <= 25, "missing relabel visits")
    return r["hit"]


def _qualified(d, case):
    """Validate even rejected rows. A malformed diagnostic is an engineering error."""
    lo, hi = pc.bounds(c.CFG)
    goal = case["target"]
    xy = (goal["range_km"], goal["speed_mps"])
    prev = pc.U0.tolist()
    teacher_flies = d["row"]["controller"].get("policy_sha256") is None
    for i, ((t, flown), (obs, raw, target, status, detail)) in enumerate(
            zip(d["plans"], d["labels"], strict=True)):
        pc.validate_label_record(obs, raw, target, status, detail, initial=i == 0)
        check(t == detail["t"] == 48*i and obs[-6:] == prev and obs[15] == obs[22]
              and abs(obs[3] - t/1200.) < 1e-12 and np.isfinite(obs).all()
              and obs[11:13] == [x/1000. for x in xy], "observation or target drift")
        check(detail["initial_plan"] == prev and detail["final_plan"] == raw
              and (not teacher_flies or raw == flown), "teacher plan mismatch")
        plans = np.asarray([flown, raw, target], float)
        check(plans.shape == (3, 6) and (plans >= lo-1e-12).all()
              and (plans <= hi+1e-12).all(), "plan outside executable bounds")
        if FIXED:
            check(not np.any(plans[:, 3:]) and obs[15] == obs[22] == 0., "fixed label drift")
        delta = plans[2] - prev
        if i:
            check((np.abs(delta) <= pc.DELTA+1e-12).all(), "unexecutable correction")
        clip = detail["clip_validation"]
        if clip["performed"]:
            check((clip["target_range_km"], clip["target_speed_mps"]) == xy,
                  "clipped label validated for wrong target")
        if status == "FEASIBLE_HOLD":
            check(raw == prev and detail["base_feasible"] is True and detail["base_complete"] is True
                  and detail["stop_reason"] in ("ITERATION_BUDGET", "NO_ACCEPTABLE_STEP"),
                  "unqualified hold")
        elif status == "ACCEPTED_IMPROVEMENT":
            check(raw != prev and detail["accepted_candidates"] > 0, "unqualified improvement")
        prev = flown
        # Absolute outputs and correction outputs use the runtime's fixed boxes.
        y = (delta + pc.DELTA) / (2*pc.DELTA) if i else (plans[2] - lo) / (hi - lo)
        yield i, status, np.asarray(obs, float), y, plans[1:].tobytes()


def _prepare(history, parent, generation, *, coverage=False, collector=None):
    """Aggregate only learner visits. Disturbances and exact goals cannot cross folds."""
    owners, fingerprints, collectors = {}, {}, {}
    names, held, counts, seen = set(), set(), [], set()
    data = {(s, h): [] for s in SPLITS for h in HEADS}
    status_counts, decisions, per_round = Counter(), Counter(), defaultdict(Counter)
    records = defaultdict(list)
    visits = []
    for item in sorted(history, key=lambda a: (a["generation"], a["case"]["case_id"])):
        g, case, split, cell = (item[k] for k in ("generation", "case", "split", "cell"))
        teach, student = item["teacher"], item["student"]
        key, seed = case["case_id"], case["scenario"]["seed"]
        xy = tuple(case["target"][x] for x in ("range_km", "speed_mps"))
        name = f"r{g}_{key}"
        check(type(g) is int and 0 <= g <= generation and name not in names and
              isinstance(cell, str) and cell and case["scenario"]["level"] == "L2"
              and case["split"] == split and split in SPLITS and (student is None) == (g == 0),
              "duplicate or invalid training visit")
        names.add(name)
        for token in (("case", key), ("seed", seed), ("goal", xy)):
            check(owners.setdefault(token, split) == split, "training/hold leakage")
        check(fingerprints.setdefault(key, case) == case, "conflicting training task")
        if split == "hold":
            held.add(case["scenario_id"])
        teacher_hit = _check_flight(teach, case, None)
        actor = None
        if g:
            actor = student["row"]["controller"]["policy_sha256"]
            check(isinstance(actor, str) and len(actor) == 64 and collectors.setdefault(g, actor) == actor
                  and (g < generation or actor == (collector or parent)["sha256"]), "wrong DAgger collector")
            student_hit = _check_flight(student, case, actor)
        else:
            student_hit = None
        d = student if g else teach
        gap = teacher_hit and student_hit is False
        stats = per_round[f"{g}_{split}"]
        stats["flights"] += 1
        stats["teacher_hits"] += int(teacher_hit)
        stats["student_hits"] += int(student_hit is True)
        stats["teacher_only_hits"] += int(gap)
        stats["student_only_hits"] += int(not teacher_hit and student_hit is True)
        used = used_plan = 0
        for i, status, x, y, plans in _qualified(d, case):
            status_counts[status] += 1
            stats["raw_labels"] += 1
            token = (seed, xy, i, status, x.tobytes(), plans)
            if status not in pc.TRAINABLE_LABEL_STATUSES:
                decision = "invalid_status"
            elif not teacher_hit:
                decision = "protect_student" if student_hit else "no_teacher_hit"
            elif len(d["labels"]) < 2:
                decision = "short_visit"
            elif token in seen:
                decision = "duplicate"
            else:
                seen.add(token)
                decision = "used"
                used += 1
                used_plan += int(i == 0)
                data[split, HEADS[int(i > 0)]].append((g, cell, seed, name, gap, x, y))
            decisions[decision] += 1
            stats[decision] += 1
        if coverage and g == generation:
            visits.append(dict(case_id=key, split=split, cell=cell, tile=item["tile"],
                               teacher_hit=teacher_hit, student_hit=student_hit,
                               raw=len(d["labels"]), used=used, plan=used_plan,
                               correction=used-used_plan))
        counts.append((split == "hold", len(d["labels"]), used))
        records[g].append(c.digest([case, split, cell, actor, teacher_hit, student_hit,
                                    d["plans"], d["labels"]]))
    check(set(records) == set(range(generation+1)), "incomplete DAgger history")
    hashes = [c.digest(records[g]) for g in range(generation+1)]
    if parent:
        prior = parent["fit_identity"]["plan_data"]
        check(hashes[:len(prior)] == prior, "adopted training history changed")
    check(all(data.values()), "no eligible labels for one head or fold")
    diagnostics = dict(status_counts=dict(status_counts), decisions=dict(decisions),
                       per_round={k: dict(v) for k, v in per_round.items()},
                       collectors={str(k): v for k, v in collectors.items()})
    if coverage:
        diagnostics["visits"] = visits
    return data, sorted(names), sorted(held), hashes, pc._fit_counts(counts), diagnostics


def _weights(rows, generation, is_fit, *, balanced=False, region_area=None):
    """Normalize within each hierarchy level so long flights get no extra mass."""
    paths = []
    cells, fields, flights, labels = defaultdict(set), defaultdict(dict), defaultdict(set), Counter()
    for g, cell, seed, name, gap, *_ in rows:
        new = bool(is_fit and not balanced and g == generation)
        field = (new, cell, seed)
        visit = (*field, name)
        cells[new].add(cell)
        f = fields[new, cell]
        f[seed] = max(f.get(seed, 0.), SPEC["gap_weight"] if is_fit and gap else 1.)
        flights[field].add(name)
        labels[visit] += 1
        paths.append(visit)
    totals = {key: sum(v.values()) for key, v in fields.items()}
    if region_area is not None:
        check(all(type(region_area.get(k)) is int and region_area[k]>0
                  for group in cells.values() for k in group), "missing region area")
        areas = {new:sum(region_area[k] for k in group) for new,group in cells.items()}
    weights = []
    for new, cell, seed, name in paths:
        mass = SPEC["new_mass"] if new else 1.-SPEC["new_mass"]
        if len(cells) == 1:
            mass = 1.
        a = fields[new, cell][seed] / totals[new, cell]
        cell_mass = (mass*a/len(cells[new]) if region_area is None
                     else mass*a*region_area[cell]/areas[new])
        weights.append(cell_mass / len(flights[new, cell, seed])
                       / labels[new, cell, seed, name])
    w = np.asarray(weights, float)
    check(np.isfinite(w).all() and (w > 0).all() and abs(w.sum()-1.) < 1e-10, "bad weights")
    return w


def _optimize(train, hold, parent, head, generation, cfg):
    """Full Adam updates. Only the disjoint hold labels select the iteration."""
    x, y, w = train
    vx, vy, vw = hold
    sizes = [pc.OBS_DIM, SPEC["hidden"], SPEC["hidden"], 6]
    seed = SPEC["seed"] + HEADS.index(head)
    rng = np.random.default_rng([seed, generation])
    params = ([np.array(z, float) for z in parent[head+"_head"]] if parent
              else pc.init(rng, sizes))
    if FIXED:
        # Keep the six-channel on-disk shape. The fixed Student projects w to
        # zero in physical units after squashing the three active outputs.
        params[-2][:, 3:] = 0.
        params[-1][3:] = 0.
    initial = c.digest([z.tolist() for z in params])
    m = [np.zeros_like(z) for z in params]
    v = [np.zeros_like(z) for z in params]
    b1, b2 = cfg["beta1"], cfg["beta2"]
    cdf = np.cumsum(w)
    cdf[-1] = 1.
    hist, best, best_step, best_params, bad = [], np.inf, -1, None, 0
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for step in range(0, cfg["steps"] + 1):
            if step:
                idx = np.searchsorted(cdf, rng.random(min(cfg["batch"], len(x))), side="right")
                z, acts = pc.forward(params, x[idx])
                s = pc.squash(z, 0., 1.)
                dloss = 2*(s-y[idx])*s*(1.-s)/s.size
                if FIXED:
                    # Average over three active outputs and block gradients from
                    # inactive logits into the two shared hidden layers.
                    dloss[:, 3:] = 0.
                    dloss[:, :3] *= 2.
                grad = pc.backward(params, acts, dloss)
                for j, (p, a) in enumerate(zip(params, grad)):
                    a += cfg["l2"]*p
                    m[j] = b1*m[j] + (1-b1)*a
                    v[j] = b2*v[j] + (1-b2)*a*a
                    p -= cfg["lr"]*(m[j]/(1.-b1**step))/(np.sqrt(v[j]/(1.-b2**step))+cfg["eps"])
            if step % cfg["eval_every"] == 0:
                diff = pc.squash(pc.forward(params, vx)[0], 0., 1.) - vy
                if FIXED:
                    diff = diff[:, :3]
                score = float(vw @ np.mean(diff**2, axis=1))
                check(np.isfinite(score), "nonfinite validation error")
                hist.append([step, score])
                if score < best - cfg["min_delta"]:
                    best, best_step, bad = score, step, 0
                    best_params = [z.copy() for z in params]
                else:
                    bad += 1
                    if bad >= cfg["patience"]:
                        break
    def rmse(a, b, weights):
        err = pc.squash(pc.forward(best_params, a)[0], 0., 1.) - b
        if FIXED:
            err = err[:, :3]
        return np.sqrt(weights @ (err**2)).tolist()
    return [z.tolist() for z in best_params], dict(
        sizes=sizes, seed=[seed, generation], initialized_from=initial, steps=step,
        best_step=best_step, best_loss=best, history=hist, train_rmse=rmse(x, y, w),
        holdout_rmse=rmse(vx, vy, vw))


def fit(history, parent, generation, experiment, *, import_first=None, balanced=False, import_center=None,
        region_area=None, hybrid=None):
    """Return a new verified policy and its JSON diagnostics without mutating the collector."""
    check(type(generation) is int and generation >= 0 and (parent is None) == (generation == 0)
          and isinstance(experiment, str) and len(experiment) == 64, "training identity")
    check(not balanced or generation == 12, "pooled weighting is a final-round ablation only")
    lineage = experiment
    if import_center is not None:
        from .curriculum_source import MODEL, SEQ_ID
        # The new curriculum branches directly from the selected g11 model.
        # Its g12 is unrelated to either g12 candidate of the old experiment.
        check(generation == 12 and import_first is None and not balanced
              and import_center == (SEQ_ID, MODEL) and experiment != SEQ_ID
              and parent["sha256"] == MODEL and parent["fit_identity"]["experiment"] == SEQ_ID
              and parent["fit_identity"]["generation"] == 11
              and len(parent["fit_identity"]["plan_data"]) == 12, "invalid center import")
        lineage = SEQ_ID
    if import_first is not None:
        # Explicit boundary between a verified, common round 1 and the first
        # divergent collection. This cannot bypass the plan-data history check.
        check(generation == 2 and parent["fit_identity"]["generation"] == 1
              and import_first == (parent["fit_identity"]["experiment"], parent["sha256"])
              and import_first[0] != experiment, "invalid first-round import")
        lineage = import_first[0]
    teacher = c.teacher_model()
    if parent is not None:
        pc.verify_policy(parent, cfg=c.CFG)
        check_arm(parent)
        old = parent["fit_identity"]
        check(old["experiment"] == lineage and old["generation"] < generation
              and not old.get("pooled_diagnostic")
              and old["fit_seed"] == parent["seed"] == SPEC["seed"]
              and old["learn_sha256"] == c.digest(SPEC)
              and parent["drag_model"] == teacher and parent["certifier_q_margin"] == c.Q
              and parent["schema"] == pc.STATUS_SCHEMA, "incompatible parent")
    sampling = c.digest(region_area) if region_area is not None else None
    if parent is not None and import_center is None:
        check(old.get("region_area_sha256")==sampling, "region weighting changed")
    actor = parent
    if hybrid is not None:
        from . import return_learning
        check(region_area is not None and not balanced and import_first is None and parent is not None,
              "return learning requires the coverage curriculum")
        return_id = return_learning.binding(parent, experiment, generation, hybrid)
        return_learning.validate_visits(history, generation, hybrid["batch"])
        retention = return_learning.protection(history, generation, hybrid["batch"])
        actor = hybrid["actor"]
    elif parent is not None:
        check("return_learning" not in old, "cannot silently disable return learning")
    data, names, held, hashes, counts, diag = _prepare(
        history, parent, generation, coverage=region_area is not None, collector=actor)
    if parent is None:
        obs = np.stack([r[-2] for head in HEADS for r in data["fit", head]])
        mu = obs.mean(axis=0)
        sd = np.maximum(obs.std(axis=0), SPEC["std_floor"])
        sd[11:13] = np.maximum(sd[11:13], SPEC["target_std_floor"])
    else:
        mu, sd = pc.feature_scale(parent, initial=False)
    lo, hi = pc.bounds(c.CFG)
    cfg = dict(SPEC["optimizer"], **SPEC["dagger" if generation else "bc"])
    identity = dict(experiment=experiment, fit_seed=SPEC["seed"], generation=generation,
                    parent=parent["sha256"] if parent else None, variant="adaptive17", arm="fixed" if FIXED else "morph",
                    teacher=teacher["sha256"], learn_sha256=c.digest(SPEC), plan_data=hashes,
                    repeated_scenarios=True, holdout_sha256=c.digest(held),
                    scaler_sha256=c.digest([mu.tolist(), sd.tolist()]),
                    label_contract=dict(schema=pc.LABEL_CONTRACT,
                                        fit_mode="use_validated_executable_training_targets"))
    if FIXED:
        identity["geometry_lock"] = ca.LOCK
    if import_first is not None or import_center is not None:
        identity["imported_experiment"] = lineage
    if sampling is not None:
        identity["region_area_sha256"] = sampling
    if balanced:
        identity["pooled_diagnostic"] = True
    if parent:
        check(identity["scaler_sha256"] == old["scaler_sha256"], "normalization changed")
    label = dict(schema=pc.LABEL_CONTRACT, raw_status_counts=diag["status_counts"],
                 excluded_statuses=sorted(pc.LABEL_STATUSES-pc.TRAINABLE_LABEL_STATUSES))
    out = dict(schema=pc.STATUS_SCHEMA, seed=SPEC["seed"], hidden=SPEC["hidden"],
               obs_mean=mu.tolist(), obs_std=sd.tolist(), bounds=[lo.tolist(), hi.tolist()],
               delta=pc.DELTA.tolist(), phases=list(pc.SPEC["phases"]), cycle_s=float(pc.CYCLE),
               certifier_q_margin=c.Q, drag_model=deepcopy(teacher), training=cfg, fit_counts=counts,
               fit_identity=identity, fit_cases=names, holdout_scenarios=held, n_flights=len(names),
               n_plans=counts["total_plans"], label_training=label)
    diag.update(identity=identity, counts=counts, weights={})
    if hybrid is not None:
        identity["return_learning"] = return_id
        diag["imitation_heads"] = {}
        diag["return_updates"] = out["return_updates"] = {}
    for head in HEADS:
        inputs = []
        for split in SPLITS:
            rows = data[split, head]
            x = np.stack([r[-2] for r in rows])
            y = np.stack([r[-1] for r in rows])
            w = _weights(rows, generation, split == "fit", balanced=balanced, region_area=region_area)
            key = ("train" if split == "fit" else "holdout")+"_"+head
            label[key+"_labels"] = len(rows)
            diag["weights"][key] = dict(n=len(rows), effective_rows=float(1./(w@w)),
                cells=len({r[1] for r in rows}), fields=len({r[2] for r in rows}),
                current_mass=float(sum(p for p, r in zip(w, rows) if r[0] == generation)),
                sha256=c.digest(w.tolist()))
            if region_area is not None:
                support = defaultdict(Counter)
                for rec, weight in zip(rows,w,strict=True):
                    g, cell = rec[:2]
                    support[cell]['n'] += 1
                    support[cell]['mass'] += float(weight)
                    if g == generation:
                        support[cell]['new_mass'] += float(weight)
                diag["weights"][key]["support"] = {k:dict(v) for k,v in support.items()}
            inputs.append(((x-mu)/sd, y, w))
        weights, info = _optimize(*inputs, actor, head, generation, cfg)
        if hybrid is not None:
            diag["imitation_heads"][head] = weights
            info["scope"] = "imitation_before_return_update"
        out[head+"_head"], out[head+"_diagnostics"] = weights, info
        diag[head] = info
    if hybrid is not None:
        joint = None
        if retention is not None:
            from . import return_guard
            raw = diag["raw_imitation_heads"] = diag["imitation_heads"]
            diag["imitation_heads"], diag["retention"] = return_guard.blend(actor, raw, retention)
            identity["retention"] = c.digest(diag["retention"])
            joint = return_guard.Joint(retention, actor, diag["imitation_heads"])
            for head in HEADS:
                diag[head]["scope"] = "hold_selected_raw_imitation_before_retention"
        for head in HEADS:
            weights = diag["imitation_heads"][head]
            weights, update = return_learning.improve(head, weights, mu, sd, hybrid["batch"],
                                                       protection=retention, joint=joint)
            update["fit_probes"] = return_learning.effect(
                head, diag["imitation_heads"][head], weights, mu, sd, history, generation)
            diag["return_updates"][head] = update
            out[head+"_head"] = weights
    policy = ca.json_value(out)
    policy["sha256"] = c.digest(policy)
    pc.verify_policy(policy, cfg=c.CFG)
    if PAIRED:
        check_arm(policy)
    return policy, ca.json_value(dict(diag, policy=policy["sha256"]))
