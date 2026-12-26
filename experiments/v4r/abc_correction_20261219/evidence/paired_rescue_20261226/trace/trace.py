"""Check archived OPEN fit records and replay policy arithmetic only. No solver or training."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
ZIP_SHA = "4eaf2a5c937232c8f9ffcfe79ca4b872a9c8a8187bf1717b7c2a1e9d330a7462"
INDEX_SHA = "25b6833127f7b4baa5e9a338ae24b5c21f3ee04f9da1f183751ec85d00dbc21a"
CL = np.array([-.005, -.0025, 0., .0025, .005])
W = np.array([0., .2, .4, .6, .8, 1.])
HEADS = ("plan", "correction")


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def digest(x):
    return sha(json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode())


def identity(x):
    return digest({k: v for k, v in x.items() if k != "sha256"})


def read_archive(folder):
    manifest = (folder / "archive_sha256.json").read_bytes()
    archive = folder / "flights.zip"
    assert sha(manifest) == INDEX_SHA and sha(archive.read_bytes()) == ZIP_SHA
    hashes = json.loads(manifest)
    with ZipFile(archive) as z:
        assert len(z.namelist()) == len(hashes) and set(z.namelist()) == set(hashes)
        raw = {k: z.read(k) for k in hashes}
    assert all(sha(v) == hashes[k] for k, v in raw.items())
    print("Verified archive and", len(raw), "member hashes.")
    return raw


def infer(p, obs, prev):
    """Reproduce policy_control.forward, squash and the 6-value plan feedback."""
    obs = np.array(obs, float)
    if prev is not None:
        obs[-6:] = prev
    x = ((obs - p["obs_mean"]) / p["obs_std"])[None, :]
    layers = p["plan_head" if prev is None else "correction_head"]
    for j in range(0, len(layers), 2):
        x = x @ np.asarray(layers[j]) + layers[j + 1]
        if j + 2 < len(layers):
            x = np.tanh(x)
    lo, hi = np.array(p["bounds"])
    if prev is None:
        return lo + (hi - lo) / (1. + np.exp(-x[0]))
    delta = np.array(p["delta"])
    return np.clip(obs[-6:] + (-delta + 2. * delta / (1. + np.exp(-x[0]))), lo, hi)


def inputs(get, r, retest, refs, models):
    """Match the actual new-example and shared retest batches, including donor removal."""
    fit = get(f"control_audit/fits/r{r:02d}.json")
    diag = fit["diagnostics"]
    orig = get(f"control_audit/returns/r{r:02d}/jobs.json")
    fresh = get(f"control_audit/returns/r{r:02d}/advantages.json")["examples"]
    proof = get(f"trial/finalproof{r}.json")
    stats = proof["stats"]
    selected = diag["imitation_heads"]
    assert digest(diag) == fit["digest"] == models["I"]["fit_identity"]["inputs"]
    assert digest(selected) == stats["raw"]
    assert digest(fresh) == diag["identity"]["return_learning"]["examples"]
    assert models["K"]["sha256"] == orig["actor"] == retest["spec"]["actor"]
    cost, donors = len(orig["selected"]), []
    for entry in orig["selected"]:
        active = [t for t in entry["trials"] if not t["skipped"]]
        cost += len(active)
        if entry["group"] == "both_miss" and entry["index"] < 13 and len(active) >= 3:
            cid = entry["case"]["case_id"]
            rank = digest([r, cid, "reserve"])
            pick = active[int(rank, 16) % len(active)]
            donors.append((-len(active), rank, cid, tuple(pick["action"])))
    reserve = max(0, cost + 2 * len(refs) - 80)
    omit = {(k, u) for _, _, k, u in sorted(donors)[:reserve]}
    reduced = [e for e in fresh if (e["case_id"], tuple(e["action"])) not in omit]
    mix = reduced + retest["examples"]
    anchors = []
    for item, ref in zip(retest["rows"], refs, strict=True):
        row = ref["data"]["row"]
        assert row["hit"] == item["reference_hit"] and ref["case"] == item["case"]
        anchor = dict(case=item["case"], reference_hit=row["hit"], collector=orig["actor"])
        if row["hit"]:
            anchor["protected_visit"] = dict(source=ref["sha256"],
                                              observations=[q["obs"] for q in ref["decisions"]])
        anchors.append(anchor)
    batch = dict(examples=mix, actor=orig["actor"], memory=dict(rows=anchors))
    assert digest(batch) == proof["batch"]
    old = get(f"trial/proof{r}.json")
    assert old["batch"] == proof["batch"] and dict(old["stats"], context=proof["context"]) == stats
    for arm in "GDE":
        origin = proof if arm == "E" else old
        assert models[arm]["fit_identity"]["inputs"] == digest([origin["stats"], batch])
    assert models["E"]["return_updates"] == proof["updates"]
    for arm, mode, samples in (("A", "fresh", fresh), ("C", "retest", mix)):
        job = get("previous/combined/jobs.json")["schedule"][f"r{r:02d}_{mode}_0"]
        assert job["source"] == digest(fit) and job["actor"] == models[arm]["sha256"]
        assert job["batch"] == digest(samples) == models[arm]["fit_identity"]["diagnostic_batch"]
    for p in models.values():
        for key in ("obs_mean", "obs_std", "bounds", "delta", "drag_model", "phases", "certifier_q_margin"):
            assert p[key] == models["K"][key]
        assert p["phases"][0] == 400. and "initial_scale" not in p
    row = dict(round=r, fresh=len(fresh), omitted_pairs=len(fresh)-len(reduced),
               added_pairs=len(retest["examples"]), C_E_pairs=len(mix),
               I_initial_equals_K=models["I"]["plan_head"] == models["K"]["plan_head"],
               protected_retest_ids=" ".join(str(a["case"]["scenario"]["seed"]) for a in anchors
                                             if a["reference_hit"]),
               fraction=stats["fraction"], raw_retest_max=stats["raw_retest_drift"],
               G_retest_max=stats["retest_drift"], A_sha=digest(fresh), C_E_sha=digest(mix),
               E_batch_with_memory_sha=digest(batch))
    for h in HEADS:
        key = h + "_head"
        assert models["I"][key] == selected[h]
        for k, i, g in zip(models["K"][key], selected[h], models["G"][key], strict=True):
            assert np.array_equal(np.array(k) + stats["fraction"] * (np.array(i)-k), g)
        for arm, base in (("A", "I"), ("C", "I"), ("E", "G")):
            meta = models[arm]["return_updates"][h]
            assert digest(models[base][key]) == meta["before_sha256"]
            assert digest(models[arm][key]) == meta["after_sha256"]
            assert models[arm][key][:-2] == models[base][key][:-2]
        update = np.vstack(models["E"][key][-2:]) - np.vstack(models["G"][key][-2:])
        active = np.flatnonzero(np.any(update != 0., axis=0))
        assert bool(len(active)) == meta["changed"]
        assert not set(active).intersection(meta["blocked_axes"])
        row[h + "_changed_columns"] = " ".join(map(str, active))
        row[h + "_blocked_columns"] = " ".join(map(str, meta["blocked_axes"]))
    return row


def first_events(u, v):
    def ids(field, extract):
        return [j for j, (x, y) in enumerate(zip(u[field], v[field], strict=True))
                if extract(x) != extract(y)]
    req = ids("requests", lambda q: q["action"])
    exe = ids("execution", lambda q: (q["committed"], q["certified_index"], q["source"], q["target"]))
    cert = ids("execution", lambda q: q["certified_index"])
    morph = ids("execution", lambda q: (q["source"], q["target"]))
    state = ids("steps", lambda q: q[2:6])
    plan = ids("plans", lambda q: q[1])
    assert all(q["committed"] for d in (u, v) for q in d["execution"])
    length = req[0]*4 if req else len(u["steps"])
    assert u["steps"][:length] == v["steps"][:length]
    assert not state or (req[0] * 4 <= exe[0] <= state[0])
    def first(x, step, delay=0):
        return step*x[0]+delay if x else None
    row = dict(plan_s=first(plan, 48), request_s=first(req, 12), execution_s=first(exe, 3),
               cl_index_s=first(cert, 3), geometry_s=first(morph, 3), state_end_s=first(state, 3, 3),
               n_requests=len(req), n_execution=len(exe), n_states=len(state))
    j, e = (req[0] if req else 0), (exe[0] if exe else 0)
    for name, d in (("L", u), ("R", v)):
        for key in ("hit", "dD_km", "dV_mps", "G"):
            row[name+"_"+key] = d["row"][key]
        for key in ("action", "continuous_cl", "delta_cl", "continuous_w", "requested_w"):
            row[name+"_"+key] = d["requests"][j][key] if req else None
        for key in ("certified_index", "certified_cl", "source", "target"):
            row[name+"_"+key] = d["execution"][e][key] if exe else None
    row["cl_cut"] = row["w_cut"] = None
    if req:
        assert j > 0
        a, b = u["requests"][j], v["requests"][j]
        if a["delta_cl"] != b["delta_cl"]:
            low, high = sorted((a["delta_cl"], b["delta_cl"]))
            cuts = [u["steps"][4*j-1][6]+z for z in (CL[1:]+CL[:-1])/2 if low < z < high]
            assert cuts and all((a["continuous_cl"]-c)*(b["continuous_cl"]-c) < 0. for c in cuts)
            row["cl_cut"] = " ".join(map(str, cuts))
        if a["requested_w"] != b["requested_w"]:
            assert abs(a["requested_w"]-b["requested_w"]) < .2000001
            row["w_cut"] = (a["requested_w"]+b["requested_w"])/2
            assert (a["continuous_w"]-row["w_cut"])*(b["continuous_w"]-row["w_cut"]) < 0.
    return row

def swaps(pair, data, models, ref, stop):
    """Stop at the first different request, never extrapolate the plant."""
    left, right = pair
    a, b = data[left], data[right]
    j = stop // 12
    assert stop < 400
    def nearest(levels, value):
        dist = abs(levels-value)
        return int(np.flatnonzero(dist <= dist.min()+1.e-12)[0])
    for initial, correction in ((left, left), (right, right), (right, left), (left, right)):
        p = None
        for n in range(j+1):
            x, y = a["requests"][n], b["requests"][n]
            if n % 4 == 0:
                obs = ref["decisions"][n//4]["obs"]
                p = infer(models[initial if n == 0 else correction], obs, p)
            # At a common physical state law_cl is affine in 1/r0 during phase zero.
            l, r = x["capped"][0], y["capped"][0]
            assert l == x["retained"][0] and r == y["retained"][0]
            assert max(l, r, p[0]) < max(x["capped"][:3])
            if l == r:
                assert abs(l-p[0]) < 1.e-12 and x["continuous_cl"] == y["continuous_cl"]
                scale = 0.
            else:
                scale = (1./p[0] - 1./l) / (1./r - 1./l)
            cl = x["continuous_cl"] + scale * (y["continuous_cl"] - x["continuous_cl"])
            prev = a["steps"][4*n-1][6] if n else ref["decisions"][0]["obs"][16]/10.
            action = 6*nearest(CL, cl-prev)+nearest(W, p[3])
            if initial == correction:
                sample = x if initial == left else y
                assert action == sample["action"]
                np.testing.assert_allclose(p, sample["retained"], atol=1.e-12, rtol=0)
            if action != x["action"] or n == j:
                yield dict(pair=pair, initial=initial, correction=correction, measured_split_s=stop,
                           checked_through_s=12*n, different_s=12*n if action != x["action"] else None,
                           cl=cl, r0=p[0], w0=p[3], proposed=action, left=x["action"], right=y["action"])
                break


def damping(models, ref, stats):
    """Evaluate the chosen fraction and its adjacent larger value on recorded K observations."""
    collector = models["K"]
    lo, hi = np.asarray(collector["bounds"])
    fraction = stats["fraction"]
    for f in (1., fraction*2., fraction):
        p = dict(collector)
        for h in HEADS:
            key = h+"_head"
            raw = models["I"][key]
            p[key] = raw if f == 1. else [
                np.asarray(k)+f*(np.asarray(i)-k) for k, i in zip(collector[key], raw, strict=True)]
        prev, shifts = None, []
        for q in ref["decisions"]:
            prev = infer(p, q["obs"], prev)
            shifts.append(np.abs((prev-q["action"])/(hi-lo)))
        a = np.asarray(shifts)
        j, axis = np.unravel_index(a.argmax(), a.shape)
        protected = ref["data"]["row"]["hit"]
        yield dict(fraction=f, chosen=f == fraction, retest_anchor=protected,
                   max_drift=a[j, axis], peak_at_s=j*48, peak_axis=axis,
                   above_retest_limit=protected and a.max() > .0005,
                   **dict(zip(("r0", "r1", "r2", "w0", "w1", "w2"), a.max(axis=0))))


def analyze(raw):
    def get(k):
        return json.loads(raw[k])
    def flight(k):
        obj = json.loads(gzip.decompress(raw[k]))
        if "record" in obj:
            rec = obj["record"]
            assert identity(rec) == rec["sha256"]
        else:
            rec = obj
            assert digest(rec["data"]) == rec["body_hash"]
        return rec
    def model(k):
        p = get(k)
        assert p["sha256"] == identity(p)
        return p
    events, samples, probes, checkpoints, drifts = [], [], [], [], []
    for r in (2, 3, 17):
        folder = f"previous/retest/r{r:02d}"
        y = get(folder+"/results.json")
        stats = get(f"trial/finalproof{r}.json")["stats"]
        refs = [flight(f"{folder}/refs/m{i}_ref.json.gz") for i in range(len(y["rows"]))]
        models = {}
        for seed in (58102182, 58102069):
            tag = dict(round=r, seed=seed)
            i, item = next((n, x) for n, x in enumerate(y["rows"]) if x["case"]["scenario"]["seed"] == seed)
            files = dict(K=f"{folder}/refs/m{i}_ref.json.gz", H=f"{folder}/pairs/m{i}.json.gz",
                         A=f"previous/combined/raw/r{r:02d}_fresh_{i}.json.gz",
                         C=f"previous/combined/raw/r{r:02d}_retest_{i}.json.gz")
            files.update({k: f"trial/raw/r{r:02d}_{k}_m{i}.gz" for k in "IGED"})
            assert sha(raw[files["K"]]) == y["refs"][f"m{i}_ref"]
            assert sha(raw[files["H"]]) == y["trials"][f"m{i}"]
            recs = {k: flight(path) for k, path in files.items()}
            data = {k: q["data"] for k, q in recs.items()}
            assert recs["H"]["intervention"] == item["intervention"]
            assert recs["H"]["actor"] == recs["K"]["actor"]
            assert data["H"]["plans"][item["index"]][1] == item["intervention"]["action"]
            assert recs["K"]["decisions"][0]["obs"] == recs["A"]["decisions"][0]["obs"]
            assert recs["K"]["decisions"][0]["obs"] == recs["C"]["decisions"][0]["obs"]
            for arm, q in recs.items():
                h = q["actor"]
                base = "previous/retest" if arm in "KH" else "previous/combined" if arm in "AC" else "trial"
                if arm not in models:
                    models[arm] = model(f"{base}/models/{h}.json")
                d = data[arm]
                row = d["row"]
                assert models[arm]["sha256"] == h == row["controller"]["policy_sha256"]
                assert item["case"] == q["case"] and q["case"]["split"] == "fit"
                assert row["case_id"] == q["case"]["case_id"] and row["seed"] == seed
                assert row["controller"]["kind"] == "student" and not d["labels"]
                assert row["t_end"] == 1200 and not row["physical_violation"]
                assert row["hit"] == (abs(row["dD_km"]) <= 5 and abs(row["dV_mps"]) <= 25)
                assert [len(d[k]) for k in ("plans", "requests", "steps", "execution")] == [25, 100, 400, 400]
                for k, dt in (("requests", 12), ("execution", 3)):
                    assert all(x["t"] == n*dt for n, x in enumerate(d[k]))
                assert all(s[1] == 3*(n+1) for n, s in enumerate(d["steps"]))
                if arm in "KAC":
                    for decision in q["decisions"]:
                        pred = infer(models[arm], decision["obs"], decision["prev"])
                        np.testing.assert_allclose(pred, decision["action"], atol=1.e-12, rtol=0)
                j = item["index"]
                req = d["requests"][4*j]
                samples.append(dict(**tag, arm=arm, hit=row["hit"], dD_km=row["dD_km"], dV_mps=row["dV_mps"],
                                    G=row["G"], at_s=48*j, r0=req["retained"][0], w0=req["continuous_w"],
                                    request=req["action"], cl=req["continuous_cl"], requested_w=req["requested_w"],
                                    target=d["execution"][16*j]["target"], advantage=item["advantage"] if arm=="H" else None,
                                    raw_sha256=sha(raw[files[arm]]), policy_sha256=h))
            for arm in "GE":
                assert data[arm]["steps"] == data["K"]["steps"]
                assert data[arm]["execution"] == data["K"]["execution"]
                assert all(x["action"] == z["action"] for x, z in
                           zip(data[arm]["requests"], data["K"]["requests"], strict=True))
                prev = None
                for n, q in enumerate(recs["K"]["decisions"]):
                    prev = infer(models[arm], q["obs"], prev)
                    np.testing.assert_allclose(prev, data[arm]["plans"][n][1], atol=1.e-12, rtol=0)
            assert abs(data["H"]["row"]["G"]-data["K"]["row"]["G"]-item["advantage"]) < 1.e-12
            for drift in damping(models, recs["K"], stats):
                drifts.append(dict(**tag, **drift))
            for pair in ("KI", "IG", "KG", "GE", "KE", "EA", "EC", "AC", "ED", "KH"):
                left, right = pair
                evt = first_events(data[left], data[right])
                events.append(dict(**tag, pair=pair, **evt))
                if pair == "KH":
                    assert item["first_request_s"] == evt["request_s"]
                    assert item["first_execution_s"] == evt["execution_s"]
                if pair in ("EA", "EC", "IG", "ED") and evt["request_s"] is not None:
                    for probe in swaps(pair, data, models, recs["K"], evt["request_s"]):
                        probes.append(dict(**tag, **probe))
        checkpoints.append(inputs(get, r, y, refs, models))
        protected = [d for d in drifts if d["round"] == r and d["retest_anchor"]]
        assert any(x["above_retest_limit"] for x in protected if x["fraction"] == 2*stats["fraction"])
        for f, metric in ((1., "raw_retest_drift"), (stats["fraction"], "retest_drift")):
            peak = max(x["max_drift"] for x in protected if x["fraction"] == f)
            assert abs(peak-stats[metric]) < 1.e-12
    return dict(events=events, flights=samples, head_swap=probes, inputs=checkpoints, damping=drifts)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all verification checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Folder containing flights.zip and archive_sha256.json")
    args = parser.parse_args()
    default = HERE.parents[2] / "curriculum_code/experiments/v4r/abc_correction_20261219/evidence/retention_20261226"
    folder = args.archive or (HERE.parents[1]/"retention_20261226" if not default.is_dir() else default)
    tables = analyze(read_archive(folder))
    for name, rows in tables.items():
        with (HERE/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
