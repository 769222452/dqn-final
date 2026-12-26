"""First-order interference control for OPEN. Fit trajectories only."""
import re
from collections import Counter
from .contract import c, np, pc, check, digest
from .arm import FIXED

SPEC = dict(schema="adaptive17/return-retention/1", rank_limit=32, max_normalized_drift=.002,
            tolerance=1.e-12, order="retested successes then current fit successes, by digest",
            hard="one full retest first; remaining rows interleaved by cycle, fixed rank budget",
            soft="all success observations at selected imitation head, max sigmoid shift",
            conflict="current eligible fit labels, equal mass per teaching case, normalized MSE",
            descent_fraction=.01, blend_steps=14, blend_fit=.01, blend_retest=.0005,
            blend="recursive plan replay on successful collector observations, fixed recorded plant",
            guard_origin="jointly blended imitation checkpoint",
            axes="project inside active non-frozen columns only",
            joint="replay both heads on every otherwise feasible proposal, plan then correction")


def materialize(history, g, batch):
    """Never ingest hold, screen, admission, historical policy actions or future disturbances."""
    from .learn import _qualified
    visits, labels = [], {"plan": [], "correction": []}
    actor = batch["actor"]
    for p in sorted((x for x in history if x["generation"] == g and x["split"] == "fit"),
                    key=lambda x: x["case"]["case_id"]):
        case, d = p["case"], p["student"]
        key = case["case_id"]
        check(case["split"] == "fit" and d["row"]["case_id"] == key and
              d["row"]["controller"]["policy_sha256"] == actor, "foreign protection visit")
        if d["row"]["hit"]:
            visits.append(dict(key=key, memory=False, obs=[a[0] for a in d["labels"]]))
        if p["teacher"]["row"]["hit"] and len(d["labels"]) >= 2:
            for j, status, x, y, _ in _qualified(d, case):
                if status in pc.TRAINABLE_LABEL_STATUSES:
                    labels["correction" if j else "plan"].append((key, x.tolist(), y.tolist()))
    for row in batch["memory"]["rows"]:
        check(row["collector"] == actor and row["case"]["split"] == "fit" and
              row["reference_hit"] is ("protected_visit" in row), "retest success inventory")
        if row["reference_hit"]:
            a, case = row["protected_visit"], row["case"]
            goal = [case["target"][k]/1000. for k in ("range_km", "speed_mps")]
            check(re.fullmatch("[0-9a-f]{64}", a["source"]) and
                  all(x[11:13] == goal for x in a["observations"]), "foreign retest anchor")
            visits.append(dict(key=case["case_id"], memory=True, obs=a["observations"]))
    visits.sort(key=lambda v: (not v["memory"], digest(v["key"])))
    check(len(set(v["key"] for v in visits)) == len(visits), "duplicate protection visit")
    for v in visits:
        x = np.array(v["obs"], float)
        check(x.shape == (25, pc.OBS_DIM) and np.isfinite(x).all() and
              np.max(abs(x[:, 3]-np.arange(25)*pc.CYCLE/1200.)) <= SPEC["tolerance"] and
              v["obs"][0][-6:] == pc.U0.tolist(), "incomplete success trajectory")
    return dict(visits=visits, labels=labels, actor=actor,
                sha256=digest([SPEC, actor, visits, labels]))


def _replay(heads, scale, x):
    """Recompute previous-plan feedback only. No claim of physical equivalence."""
    lo, hi = pc.bounds(c.CFG)
    u = np.broadcast_to(pc.U0, (len(x), 6))
    out = []
    for j in range(25):
        obs = x[:, j].copy()
        obs[:, -6:] = u
        h = "correction" if j else "plan"
        mu, sd = scale[h]
        z = pc.forward(heads[h], (obs-mu)/sd)[0]
        u = np.clip(u+pc.squash(z, -pc.DELTA, pc.DELTA), lo, hi) if j else pc.squash(z, lo, hi)
        if FIXED:
            u[:,3:] = 0.
        out.append((u-lo)/(hi-lo))
    return np.stack(out, axis=1)


def blend(actor, selected, ctx):
    """One common dyadic fraction for BOTH heads. Keep the unblended checkpoint for audit."""
    check(actor["sha256"] == ctx["actor"], "wrong retention actor")
    visits = ctx["visits"]
    memory = np.array([v["memory"] for v in visits], bool)
    info = dict(context=ctx["sha256"], cases=len(visits), retests=int(memory.sum()),
                raw=digest(selected), fraction=1., fit_drift=0., retest_drift=0.)
    if not visits:
        return selected, info
    scale = {h: pc.feature_scale(actor, initial=h == "plan") for h in selected}
    layers = {h: [np.asarray(w, float) for w in actor[h+"_head"]] for h in selected}
    x = np.array([v["obs"] for v in visits], float)
    ref = _replay(layers, scale, x)
    for k in range(SPEC["blend_steps"]+1):
        f = 2.**-k
        mix = {h: [(a+f*(b-a) if k else np.asarray(b, float))
                   for a, b in zip(layers[h], selected[h], strict=True)] for h in layers}
        drift = np.abs(_replay(mix, scale, x)-ref).max(axis=(1, 2))
        fit = float(drift[~memory].max(initial=0.))
        retest = float(drift[memory].max(initial=0.))
        if not k:
            info.update(raw_fit_drift=fit, raw_retest_drift=retest)
        if fit <= SPEC["blend_fit"] and retest <= SPEC["blend_retest"]:
            info.update(fraction=f, fit_drift=fit, retest_drift=retest)
            return {h: [a.tolist() for a in v] for h, v in mix.items()}, info
    return {h: actor[h+"_head"] for h in selected}, dict(info, fraction=0.)


class Joint:
    """Constrain both outputs together, including the effect of previous plans on future inputs."""
    def __init__(self, ctx, actor, baseline):
        check(actor["sha256"] == ctx["actor"] and set(baseline)=={"plan","correction"},
              "joint replay identity")
        self.heads = {h: [np.asarray(a,float) for a in w] for h,w in baseline.items()}
        self.scale = {h: pc.feature_scale(actor, initial=h=="plan") for h in baseline}
        self.x = np.array([v["obs"] for v in ctx["visits"]], float)
        self.memory = np.array([v["memory"] for v in ctx["visits"]], bool)
        self.todo = ["plan", "correction"]
        if len(self.x):
            weights = {h: [np.asarray(a,float) for a in actor[h+"_head"]] for h in baseline}
            self.ref = _replay(weights,self.scale,self.x)

    def test(self, head, trial):
        check(self.todo and head == self.todo[0], "wrong joint projection order")
        fit = repeat = 0.
        if len(self.x):
            out = _replay({**self.heads, head: trial}, self.scale, self.x)
            shift = np.abs(out-self.ref).max(axis=(1,2))
            fit = float(shift[~self.memory].max(initial=0.))
            repeat = float(shift[self.memory].max(initial=0.))
        if fit <= SPEC["blend_fit"] and repeat <= SPEC["blend_retest"]:
            return dict(joint_fit_drift=fit, joint_retest_drift=repeat)
        return None

    def commit(self, head, weights):
        arrays = [np.asarray(a, float) for a in weights]
        check(self.test(head, arrays) is not None, "joint drift after serialization")
        self.heads[head] = arrays
        self.todo.pop(0)


class Guard:
    """Keep a null space for reward learning and certify each realized parameter difference."""
    def __init__(self, ctx, head, params, mu, sd, joint):
        def features(obs):
            x = np.asarray(obs, float).reshape(-1, pc.OBS_DIM)
            z, acts = pc.forward(params, (x-mu)/sd)
            return np.column_stack([acts[-2], np.ones(len(x))]), z
        visits = ctx["visits"]
        times = (0,) if head == "plan" else range(1, 25)
        first = int(bool(visits and visits[0]["memory"]))
        obs = [v["obs"][j] for v in visits[:first] for j in times]
        obs.extend(v["obs"][j] for j in times for v in visits[first:])
        self.f, self.z = features(obs)
        self.s = pc.squash(self.z, 0., 1.)
        self.hard = self.f[:SPEC["rank_limit"]]
        _, d, vt = np.linalg.svd(self.hard, full_matrices=False)
        q = vt[d > SPEC["tolerance"]]
        self.P = np.eye(self.f.shape[1])-q.T @ q
        labels = ctx["labels"][head]
        counts = Counter(row[0] for row in labels)
        self.w = np.array([1./(counts[k]*len(counts)) for k, _, _ in labels])
        self.tf, self.tz = features([x for _, x, _ in labels])
        self.y = np.asarray([y for _, _, y in labels], float).reshape(-1, 6)
        s = pc.squash(self.tz, 0., 1.)
        self.loss = self.mse(s)
        grad = self.tf.T @ (self.w[:, None]*(s-self.y)*s*(1.-s))/3.
        if FIXED:
            grad[:,3:] = 0.
            grad[:,:3] *= 2.
        self.grad = self.P @ grad
        self.norm = float(np.linalg.norm(self.grad))
        self.head, self.joint = head, joint
        check(joint is not None and all(np.array_equal(a,b) for a,b in
              zip(joint.heads[head],params,strict=True)), "inconsistent guard origin")
        proof = joint.test(head,params)
        check(proof is not None, "invalid guard origin")
        self.record = dict(context=ctx["sha256"], success_states=len(obs), hard=len(self.hard),
                           rank=len(q), teacher_states=len(labels), teacher_loss=self.loss,
                           projected_gradient=self.norm, conflict_repairs=0, rejected=0,
                           teacher_after=self.loss, hard_logit_shift=0., max_shift=0., directional=0.,
                           **proof)

    def mse(self, pred):
        n = 3 if FIXED else 6
        return float(self.w @ np.mean((pred[:,:n]-self.y[:,:n])**2, axis=1))

    def restrict(self, step):
        step = self.P @ step
        # An unobserved, canceled or already blocked column cannot be revived by imitation.
        gradient = self.grad * np.any(step != 0., axis=0)
        norm = float(np.linalg.norm(gradient))
        if norm <= SPEC["tolerance"]:
            return step
        unit = gradient/norm
        bad = float(np.sum(unit*step))
        if bad > 0.:
            self.record["conflict_repairs"] += 1
            # A strictly inward component leaves room for sigmoid curvature.
            step -= (bad+SPEC["descent_fraction"]*np.linalg.norm(step))*unit
        return step

    def measure(self, diff, trial):
        hard = float(np.abs(self.hard @ diff).max(initial=0.))
        shift = float(np.abs(pc.squash(self.z+self.f @ diff, 0., 1.)-self.s).max(initial=0.))
        loss = self.mse(pc.squash(self.tz+self.tf @ diff, 0., 1.))
        delta = float(np.sum(self.grad*diff))
        if not (hard <= SPEC["tolerance"] and shift <= SPEC["max_normalized_drift"]
                and delta <= SPEC["tolerance"] and loss <= self.loss+SPEC["tolerance"]):
            self.record["rejected"] += 1
            return None
        proof = self.joint.test(self.head,trial)
        if proof is None:
            self.record["rejected"] += 1
            return None
        return dict(teacher_after=loss, hard_logit_shift=hard, max_shift=shift, directional=delta, **proof)
