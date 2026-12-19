"""Audit the original and two repair evaluations, then report matched development effects."""

import argparse
from collections import Counter
import csv
import io
from pathlib import Path
import numpy as np

import launch
from app import batches as b, contract as c, dual, head_panel as h, repair
from run_repair import SOURCE, PANEL

REF_LIST = "845d48ea753231d4ebeab724833258bcbce25d75a961f9a7d27abb2d4744338e"
BASE = "abc_v1"
PHYSICAL = "PHYSICAL_CONSTRAINT_VIOLATION"
REJECTED = "CERTIFICATION_REJECTED"


def check_reference(folder):
    checksum = folder / "evidence.sha256"
    c.check(c.file_sha256(checksum) == REF_LIST, "unexpected reference inventory")
    lines = checksum.read_text().splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        path = folder / name
        c.check(
            path.resolve().is_relative_to(folder.resolve()) and c.file_sha256(path) == digest,
            "changed source evidence " + name,
        )
    c.check(len(lines) == 411, "incomplete inventory")


def inventory(root, panel, count):
    meta = c.read(root / "identity.json")
    done = c.read(root / "done.json")
    c.check(
        c.content_hash({k: v for k, v in meta.items() if k != "id"}) == meta["id"] == done["experiment"]
        and done["status"] == "COMPLETE"
        and done["flights"] == count
        and meta["test_access"] is False
        and done["test_used"] is False
        and meta["source"]["commit"] == SOURCE
        and meta["source"]["source_clean"]
        and meta["physics"]["sha256"] == c.RULES["physical"]
        and meta["physics"]["candidate_count"] == 2091
        and c.content_hash(meta["config"]) == c.RULES["config"]
        and meta["teacher"] == c.teacher_model()["sha256"]
        and meta["seed"] == 17
        and panel == c.read(root / "panel.json")
        and c.content_hash(panel) == PANEL
        and len(list(root.glob("morph/*/records/*.json.gz"))) == count
        and not list(root.rglob("errors")),
        "incompatible or incomplete evidence " + str(root),
    )
    return meta, done


def load_rows(root, panel, jobs, count):
    meta, done = inventory(root, panel, count)
    out = {}
    for band, tag, folder, model in jobs:
        idx = c.file_sha256(root / "morph" / folder / "index.json")
        expected = done["indices"][folder] if count == 360 else done["scores"][folder]["index"]
        c.check(idx == expected and (band, tag) not in out, "wrong index or duplicated batch")
        rows = b.read_rows(root / "morph", folder, c.NET, panel[band], meta, model)
        c.check(len(rows) == len(panel[band]) == 40, "incomplete method")
        for row, case in zip(rows, panel[band], strict=True):
            c.check(
                row["case_id"] == case["case_id"]
                and row["scenario_id"] == case["scenario_id"]
                and row["controller"]["policy_sha256"] == model["sha256"]
                and row["target_range_km"] == case["target"]["range_km"]
                and row["target_speed_mps"] == case["target"]["speed_mps"],
                "unaligned task",
            )
        out[band, tag] = rows
    return out, meta["id"]


def stats(rows):
    complete = [r for r in rows if r["failure_category"] in ("COMPLETED_HIT", "COMPLETED_MISS")]
    mean = lambda v: float(np.mean(v))
    return dict(
        n=len(rows),
        hits=sum(r["hit"] for r in rows),
        mean_G=mean([r["G"] for r in rows]),
        categories=dict(Counter(r["failure_category"] for r in rows)),
        completed=len(complete),
        completed_range_mae_km=mean([abs(r["dD"]) for r in complete]),
        completed_speed_mae_mps=mean([abs(r["dV"]) for r in complete]),
        switches_mean=mean([r["n_switches"] for r in rows]),
        worker_seconds=sum(r["wall_s"] for r in rows),
        oracle_attempts=sum(r["evidence_stats"]["oracle_attempts"] for r in rows),
    )


def difference(original, new):
    # Input order is ABC 20 scene pairs then legacy 20 scene pairs for pooling.
    c.check(len(original) == len(new) and len(new) in (40, 80), "wrong pair count")
    arr = []
    for x, y in zip(original, new, strict=True):
        c.check(
            x["case_id"] == y["case_id"] and x["scenario_id"] == y["scenario_id"], "mismatched pair"
        )
        arr.append([int(y["hit"]) - int(x["hit"]), y["G"] - x["G"]])
    for l, r in zip(new[::2], new[1::2]):
        c.check(l["scenario_id"] == r["scenario_id"], "split disturbance")
    a = np.array(arr, float)
    rng = np.random.default_rng(20261219)
    draws = []
    for panel in a.reshape(-1, 20, 2, 2):
        paired = panel.mean(axis=1)
        draws.append(paired[rng.integers(20, size=(10000, 20))].mean(axis=1))
    ci = np.quantile(np.mean(draws, axis=0), [0.025, 0.975], axis=0)
    return dict(
        gains=int((a[:, 0] > 0).sum()),
        losses=int((a[:, 0] < 0).sum()),
        delta_hits=int(a[:, 0].sum()),
        delta_hit_rate=float(a[:, 0].mean()),
        delta_G=float(a[:, 1].mean()),
        rate_interval=ci[:, 0].tolist(),
        return_interval=ci[:, 1].tolist(),
        new_violations=[
            y["case_id"]
            for x, y in zip(original, new)
            if y["physical_violation"] and not x["physical_violation"]
        ],
    )


def csv_data(rows):
    data = io.StringIO()
    w = csv.DictWriter(data, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return data.getvalue().encode("utf-8-sig")


def run(work, out, include_dual):
    check_reference(work / "ref")
    models = h.reference_models(launch.BASE / "evidence")
    panel = h.panels(models)
    c.runtime()
    c.check(c.content_hash(panel) == PANEL, "unregistered panel")
    jobs = [
        (name, tag, f"cross_{name}_{tag}", models[tag])
        for name, tags in h.METHODS.items()
        for tag in tags
    ]
    raw, refid = load_rows(work / "ref/results", panel, jobs, 360)
    print("ORIGINAL_VERIFIED", refid, flush=True)
    sources = dict(reference=refid)
    tags = {BASE: "11", "legacy_v1": "old1", "legacy_v8": "old8"}
    methods = {
        key: sum([raw[band, tag] for band in ("abc", "legacy")], []) for key, tag in tags.items()
    }
    trials = [("swap", "repair", "evaluation", repair.load(work / "evaluation/repair_s17.json"))]
    if include_dual:
        trials.append(
            ("dual", "dual", "dual_eval", dual.verify(c.read(work / "loss/policy_dual.json")))
        )
    for tag, prefix, folder, model in trials:
        jobs = [(p, tag, prefix + "_" + p, model) for p in ("abc", "legacy")]
        incoming, sources[tag] = load_rows(work / folder, panel, jobs, 80)
        methods[tag] = incoming["abc", tag] + incoming["legacy", tag]
        print("CANDIDATE_VERIFIED", tag, sources[tag], flush=True)
    groups = {"abc": slice(0, 40), "legacy": slice(40, 80), "pooled": slice(0, 80)}
    report = dict(
        development_only=True,
        formal_test=False,
        automatic_adoption=False,
        experiments=sources,
        bootstrap=dict(seed=20261219, n=10000, unit="scene_pair_within_panel"),
        by_panel={},
        by_band={},
        paired={},
        subgroups={},
    )
    cases = panel["abc"] + panel["legacy"]
    for group, sl in groups.items():
        report["by_panel"][group] = {k: stats(v[sl]) for k, v in methods.items()}
        report["paired"][group] = {
            k + "_vs_" + p: difference(methods[p][sl], v[sl])
            for k, v in methods.items()
            if k in ("dual", "swap")
            for p in (BASE, "legacy_v1", "legacy_v8")
        }
    for band in ("A", "B", "C", "F", "M"):
        report["by_band"][band] = {
            k: stats([r for case, r in zip(cases, v) if case["support_band"] == band])
            for k, v in methods.items()
        }
    rows = []
    groups = {}
    for i, case in enumerate(cases):
        old, new = methods["legacy_v1"][i], methods[BASE][i]
        where = (
            "both_hit"
            if old["hit"] and new["hit"]
            else "new_only"
            if new["hit"]
            else ("old_only" if old["hit"] else "both_missed")
        )
        loss14 = (
            where == "old_only"
            and new["failure_category"] == "COMPLETED_MISS"
            and abs(new["dD"]) > 5
            and abs(new["dV"]) <= 25
        )
        groups.setdefault(where, []).append(i)
        groups.setdefault("selected_14" if loss14 else "remaining_66", []).append(i)
        for tag, seq in methods.items():
            r = seq[i]
            rows.append(
                dict(
                    case_id=case["case_id"],
                    scene=case["scenario_id"],
                    band=case["support_band"],
                    cohort=where,
                    prior_range_subset=loss14,
                    method=tag,
                    hit=r["hit"],
                    category=r["failure_category"],
                    reason=r["reason"],
                    G=r["G"],
                    t_end=r["t_end"],
                    target_range=r["target_range_km"],
                    target_speed=r["target_speed_mps"],
                    dD_km=r["dD"],
                    dV_mps=r["dV"],
                    physical_violation=r["physical_violation"],
                    switches=r["n_switches"],
                    oracle_attempts=r["evidence_stats"]["oracle_attempts"],
                    wall_s=r["wall_s"],
                    policy_sha256=r["controller"]["policy_sha256"],
                    record_sha256=r["record_sha256"],
                )
            )
    c.check(
        len(groups["selected_14"]) == 14 and len(groups["remaining_66"]) == 66, "wrong prior subset"
    )
    for group, indices in groups.items():
        report["subgroups"][group] = dict(
            n=len(indices), hits={tag: sum(v[j]["hit"] for j in indices) for tag, v in methods.items()}
        )
    b.save(out / "summary.json", report)
    b.atom(out / "cases.csv", csv_data(rows))
    print(report["subgroups"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--swap-only", action="store_true")
    args = p.parse_args()
    run(args.work.resolve(), args.out.resolve(), not args.swap_only)
