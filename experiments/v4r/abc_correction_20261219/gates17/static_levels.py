"""Audit six drag-level selectors on archived, unlocked Early17 training inputs.

Run from the experiment root with python -B -m gates17.static_levels.
No flight integration or model training. Each candidate score is evaluated on
the nominal table at its own equal-lift angle, not on the truth plant.
"""
import csv
import io
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.interpolate import PchipInterpolator

from ars17.engine import load, save, ids, CASES
from center17 import atom, check, digest, file_sha256
from . import policy as p

EARLY = Path(os.environ["EARLY17_ROOT"])
REVIEW = Path(os.environ["GATES17_ROOT"]) / "review"
KEY = "232fda851165eb73ca6faf2bc6ffe3e1b9e17085fa297c1c1e40c596a62e2143"
PERIOD, SIZE, SEED = 100, 40, 2026122318
LEVELS = (0., .2, .4, .6, .8, 1.)
LAM = .25


def csv_file(name, rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atom(REVIEW / name, out.getvalue().encode("utf-8-sig"))


def sample():
    protocol = load(EARLY / "protocol.json")
    mode = load(EARLY / "policies/a04.json")
    rec = load(EARLY / "receipts/actions.json")
    check(mode["key"] == rec["protocol"] == digest(protocol) == KEY, "training identity")
    check(mode["rule"] == {"mode": "forced", "name": "a04"} and
          protocol["search"]["schedules"]["a04"] == [0, 1200], "zero-only reference")
    check([r["seed"] for r in rec["records"]["a04"]] == ids("fit"), "training sample")
    blocks = defaultdict(lambda: defaultdict(list))
    requests, cases, switches = Counter(), Counter(), Counter()
    seen = set()
    total = locked = duplicate = 0
    for row in rec["records"]["a04"]:
        k = row["seed"]
        file = EARLY / "flights/a04" / f"{k}.json.gz"
        z = load(file)
        d = z["data"]
        check(z["key"] == KEY and z["case"] == CASES[k] and z["model"] == digest(mode)
              and z["digest"] == digest(d) and row["sha256"] == file_sha256(file), "record")
        wanted = [r["requested_w"] for r in d["requests"]]
        requests.update(wanted)
        cases.update(set(wanted))
        last, count, busy = -100, 0, set()
        for i,e in enumerate(d["execution"]):
            t = e["t"]
            check(t == i*3 and e["requested_w"] == wanted[i//4], "time or request")
            if t-last < 8:
                busy.add(t)
            delta = e["switches"] - count
            check(delta in (0,1) and not (delta and t in busy), "locked switch")
            if delta:
                switches[e["requested_w"]] += 1
                last, count = t, e["switches"]
        check(count == d["row"]["n_switches"], "switch accounting")
        for t, mach, cl, current, old, new in d["relay"]["samples"]:
            total += 1
            e = d["execution"][int(t//3)]
            check(t == e["t"] and e["requested_w"] == 0 and e["certified_cl"] == cl, "binding")
            if t in busy:
                locked += 1
                continue
            check(e["target"] == new, "archived selected geometry")
            if (mach,cl) in seen:
                duplicate += 1
                continue
            seen.add((mach,cl))
            blocks[int(t//PERIOD)][k].append((k,int(t),mach,cl,current,old,new))

    rng = np.random.default_rng(SEED)
    chosen = []
    for slot in range(1200//PERIOD):
        group = blocks[slot]
        check(len(group) >= SIZE, "insufficient distinct cases")
        for k in rng.choice(sorted(group), size=SIZE, replace=False):
            vals = group[int(k)]
            chosen.append(vals[int(rng.integers(len(vals)))])
    n = len(chosen)
    check(len({(s[2],s[3])for s in chosen}) == n == SIZE*12, "duplicate Mach and CL")
    stats = dict(raw_rows=total, excluded_locked=locked, repeated_inputs=duplicate,
                 unique_unlocked=len(seen), sampled=n, represented_cases=len({s[0] for s in chosen}),
                 sampling_seed=SEED, seconds_per_block=PERIOD, cases_per_block=SIZE,
                 exposure=[dict(w=w,requests=requests[w],cases=cases[w],switches=switches[w]) for w in LEVELS])
    return chosen,stats


def paired(db, ref, item):
    k,t,mach,cl,cur,idx0,idx1 = item
    alpha,cd,ok = db.equal_lift(mach,cl)
    refcurve = PchipInterpolator(db.A,db.curves(mach,[ref])[0,:,1],extrapolate=False)
    s = np.full_like(cd, np.nan)
    s[ok] = (1-LAM)*cd[ok] + LAM*refcurve(alpha[ok])
    check(np.isfinite(s[ok]).all() and ok.sum()>1 and np.ptp(s[ok])>1.e-15, "equal lift")
    level = (s - np.min(s[ok])) / np.ptp(s[ok])
    result = []
    for w in LEVELS:
        db.level = w
        old = db.generate(mach,cl,current=cur)
        new = p.generate(db,ref,mach,cl,cur,LAM,db.generate)
        i,j = old["geometry_index"],new["geometry_index"]
        check(ok[i] and ok[j] and old["status"]==new["status"]=="MATCHED", "unmatched")
        check(new.get("nominal_index", i) == i and old["feasible_count"]==new["feasible_count"]==int(ok.sum()), "scope")
        if w==0:
            check((i,j)==(idx0,idx1), "historical replay")
        else:
            check(old["morph_level"]==w and new["morph_level"]==w, "level mismatch")
        errors = np.full_like(cd,np.inf)
        errors[ok] = np.abs(level[ok]-w) if w else s[ok]
        winner = int(np.argmin(errors))
        if cur is not None and ok[cur] and abs(errors[cur]-errors[winner]) <= (db.LEVEL_KEEP if w else 1e-12):
            winner = cur
        check(j == winner, "ranking/keep mismatch")
        a,b = old["CD"],new["CD"]
        check(a>0 and b>0 and abs(a-cd[i])<1.e-10 and abs(b-cd[j])<1.e-10, "nominal CD mismatch")
        result.append(dict(seed=k,time_s=t,mach=mach,CL=cl,current=cur,w=w,n=int(ok.sum()),
            old=i,new=j,changed=int(i!=j),nominal_CD_old=a,nominal_CD_new=b,dCD=b-a,
            dCD_pct=100*(b-a)/a,score_level_old=float(level[i]),score_level_new=float(level[j]),
            err_old=float(abs(level[i]-w)),err_new=float(abs(level[j]-w))))
    return result


def main():
    chosen,source = sample()
    env = p.ca.runtime()
    db = env.db
    check(env.start == 1262 and db.fixed is None and len(db.candidates)==2091, "state")
    prior = db.level
    try:
        rows = [r for item in chosen for r in paired(db,env.start,item)]
    finally:
        db.level = prior
    summary = []
    for w in LEVELS:
        a = [r for r in rows if r["w"]==w]
        summary.append(dict(w=w,n=len(a),changed=sum(r["changed"]for r in a),
             changed_pct=100*mean(r["changed"]for r in a),
             mean_dCD=mean(r["dCD"]for r in a), mean_abs_dCD=mean(abs(r["dCD"])for r in a),
             mean_dCD_pct=mean(r["dCD_pct"]for r in a),
             mean_abs_dCD_pct=mean(abs(r["dCD_pct"])for r in a),
             mae_score_old=mean(r["err_old"]for r in a), mae_score_new=mean(r["err_new"]for r in a)))
    csv_file("static_levels.csv",rows)
    csv_file("static_levels_summary.csv",summary)
    audit = dict(source_key=KEY, source_role="a04", lambda_score=LAM,
        selector_sha256=file_sha256(Path(p.__file__)),script_sha256=file_sha256(Path(__file__)),
        method="Twelve time blocks, 40 distinct random fit cases per block, one random distinct unlocked zero-request query per case. Reevaluate that same input at six levels.",
        interpretation="Normalized score errors are relative to the new selector's own score. They are not independent evidence of true drag, flight safety, switching rate or mission performance.",
        scope="Only the archived zero-request input distribution. A hypothetical change in geometry does not prove an executed switch.",
        source=source, summary=summary)
    save(REVIEW/"static_levels.json",audit)
    print(source)
    for s in summary:
        print(s)


if __name__=="__main__":
    main()
