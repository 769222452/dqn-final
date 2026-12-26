"""Paired 2x2 head-interchange diagnostic. No fitting, policy selection or admission."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import gzip
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile

from adaptive17 import flights
from adaptive17.contract import ROOT, c, pc, digest, file_sha256, save, check
from adaptive17.curriculum import init_worker, OPEN

SOURCE = "d1db3635efa3ace4092f5e8f2e9991906c81a5ef45f34770b3e5274152b08a57"
PARENTS = {
    "22": "82d9b8186966695e9eb68be26296dbc9888f6d3e08565ecd92f086bee77003a5",
    "33": "401f8118c41a59983c4862bc559c9a1861d2639869d9c4db09707b0cee23eb92",
}
KIND = "posthoc-2x2-diagnostic-only"
# Only recorded training metadata and the two parameter arrays can differ.
VARIABLE = frozenset(("sha256", "fit_identity", "correction_diagnostics", "plan_diagnostics",
                      "fit_cases", "fit_counts", "holdout_scenarios", "label_training",
                      "n_flights", "n_plans", "return_updates", "plan_head", "correction_head"))


def compatible(p, q):
    for k in (set(p) | set(q)) - VARIABLE:
        check(k in p and k in q and digest(p[k]) == digest(q[k]), "control field differs: " + k)
    for k in ("arm", "experiment", "fit_seed", "teacher", "variant", "geometry_lock",
              "scaler_sha256", "anchor_sha256"):
        check(p["fit_identity"].get(k) == q["fit_identity"].get(k), "fit contract differs: " + k)
    for head in ("plan_head", "correction_head"):
        check(digest(p[head]) != digest(q[head]), "indistinguishable heads: " + head)


def cross(initial, correction):
    compatible(initial, correction)
    p = deepcopy(initial)
    del p["sha256"]
    p["correction_head"] = deepcopy(correction["correction_head"])
    # Training information describes the donors only, never a newly fitted student.
    p["fit_identity"] = dict(arm="morph", variant=KIND, fit_seed=initial["seed"],
                             diagnostic_only=True, plan_from=initial["sha256"],
                             correction_from=correction["sha256"])
    for field in ("return_updates", "correction_diagnostics", "plan_diagnostics"):
        p.pop(field, None)
    p["sha256"] = digest(p)
    return pc.verify_policy(p, cfg=c.CFG)


def validate(raw, key, m, case):
    d = json.loads(gzip.decompress(raw))
    check(d["actor"] == m["sha256"] and d["key"] == key and d["case"] == case
          and d["name"] == case["case_id"] and d["mode"] == c.NET
          and digest(d["data"]) == d["body_hash"], "flight binding mismatch")
    row = flights.check_flight(d["data"], case, m["sha256"], c.NET, policies={m["sha256"]: m})
    return {k: row[k] for k in ("case_id", "target_range_km", "target_speed_mps", "seed", "hit",
                                    "failure_category", "G", "dD_km", "dV_mps", "physical_violation",
                                    "min_margin", "n_switches")}


def archive(path):
    check(file_sha256(path) == SOURCE, "unexpected source archive")
    raw_hashes, models, rows, cases = {}, {}, {}, None
    with ZipFile(path) as z:
        def get(name):
            data = z.read(name)
            raw_hashes[name] = hashlib.sha256(data).hexdigest()
            return data
        for arm, h in PARENTS.items():
            p = json.loads(get(f"diagnostic/models/{h}.json"))
            check(p["sha256"] == h and p["seed"] == 17, "unexpected actor")
            models[arm] = pc.verify_policy(p, cfg=c.CFG)
            name = f"diagnostic/historical/{h}/"
            manifest = json.loads(get(name + "input.json"))
            check(manifest["actor"] == h and manifest["science"] == c.PIN
                  and digest(manifest["config"]) == digest(c.CFG), "physics or configuration mismatch")
            if cases is None:
                cases = manifest["cases"]
            check(cases == manifest["cases"] and len(cases) == 4, "historical panels differ")
            rows[arm] = {}
            for k, x in cases.items():
                check(k == x["case_id"] and x["split"] == "fit", "wrong historical input")
                rows[arm][k] = validate(get(name+k+".gz"), digest(manifest), p, x)
    compatible(models["22"], models["33"])
    return raw_hashes, models, rows, cases


def contrast(values):
    # Average conditional differences, not a performance estimate.
    a, b, c0, d = (values[k] for k in ("22", "23", "32", "33"))
    return dict(initial_at_C2=c0-a, initial_at_C3=d-b, correction_at_P2=b-a,
                correction_at_P3=d-c0, interaction=d-c0-b+a)


def main(path):
    check(OPEN and ROOT.name == "crossover", "isolated OPEN crossover root required")
    raw_hashes, models, rows, cases = archive(path)
    for arm in ("23", "32"):
        m = cross(models[arm[0]*2], models[arm[1]*2])
        check(flights.publish_model(m) == m["sha256"], "cross model binding")
        models[arm] = m
        rows[arm] = {}
    meta = dict(kind=KIND, archive_sha256=SOURCE, inputs=raw_hashes, science=c.PIN,
                evaluator_sha256=file_sha256(Path(__file__)), cases=cases, configuration=c.CFG,
                policies={k: m["sha256"] for k, m in models.items()},
                label="first digit: initial head, second digit: correction head; 2=R2, 3=R3 proposal")
    key = digest(meta)
    save(ROOT/"manifest.json", meta)
    worker_jobs = {(arm, k): ROOT/"raw"/arm/(k+".gz") for arm in ("23", "32") for k in cases}
    hashes = {}
    print("START", key, "jobs", len(worker_jobs), flush=True)
    with ProcessPoolExecutor(2, mp_context=get_context("spawn"), initializer=init_worker) as pool:
        futures = {pool.submit(flights.work, key, k, cases[k], models[arm]["sha256"], c.NET, False): (arm, k)
                   for (arm, k), dst in worker_jobs.items() if not dst.exists()}
        for f in as_completed(futures):
            arm, k = futures[f]
            raw, _, _ = f.result()
            validate(raw, key, models[arm], cases[k])
            c.atom(worker_jobs[arm, k], raw)
            print("NEW", arm, k, flush=True)
    for (arm, k), dst in worker_jobs.items():
        rows[arm][k] = validate(dst.read_bytes(), key, models[arm], cases[k])
        hashes[dst.relative_to(ROOT).as_posix()] = file_sha256(dst)
    effects = {k: {name: contrast({arm: by_case[k][name] for arm, by_case in rows.items()})
                   for name in ("hit", "G", "dD_km", "dV_mps")} for k in cases}
    save(ROOT/"summary.json", dict(kind=KIND, manifest_sha256=key, evidence=hashes,
          rows=rows, differences=effects, archived=8, crossover=8))
    for arm, by_case in sorted(rows.items()):
        for k, row in sorted(by_case.items()):
            print(arm, k, row["hit"], round(row["dD_km"], 4), round(row["dV_mps"], 4),
                  row["failure_category"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prior_archive", type=Path)
    main(parser.parse_args().prior_archive)
