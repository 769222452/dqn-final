"""Neutral-pair integration, leakage and rejection checks. No flight required."""

import os, sys, tempfile
from pathlib import Path

base = Path(__file__).resolve().parents[1]
src = Path(os.environ["LABEL_SRC"])
sys.path[:0] = [str(base), str(src / "src"), str(src)]
from app import contract as c, cohorts as a, batches as b, diagnostics as g, paired_evidence as e
from app.admission import compare
from app.longitudinal import DevelopmentLedger
from app.runner import transition


def rejected(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("accepted invalid evidence")


def main():
    cases, held = a.fit_block()
    dev = a.panel("development")
    gate = a.panel("gate02")
    meta = dict(
        id="check",
        seed=17,
        variant="guarded",
        teacher=c.teacher_model()["sha256"],
        design=dict(
            rounds=30,
            train=[a.entry("repeat_R0", cases)],
            dev=a.entry("development", dev),
            gate=[a.entry("admission", gate)],
        ),
    )
    with tempfile.TemporaryDirectory(dir=str(base)) as td:
        for arm in ["fixed", "morph"]:
            root = Path(td) / arm
            k = b.prepare(root, meta, "round_00", c.LABEL, cases, None)
            assert len(k) == 800 and k == b.prepare(root, meta, "round_00", c.LABEL, cases, None)
            rejected(lambda: b.prepare(root, meta, "round_00", c.LABEL, cases[::-1], None))
            actor = dict(
                fit_identity=dict(geometry_lock=None if arm == "morph" else c.LOCK, experiment="check"),
                seed=17,
                drag_model=dict(sha256=meta["teacher"]),
                sha256="stub",
                fit_cases=["r0_" + t["case_id"] for t in cases[:600]],
            )
            assert len(b.prepare(root, meta, "development_v01", c.NET, dev, actor)) == 800
            assert len(b.prepare(root, meta, "candidate_v02", c.NET, gate, actor)) == 800
            bad = dict(actor, fit_cases=["r0_" + dev[0]["case_id"]])
            rejected(lambda: b.prepare(root, meta, "development_v01", c.NET, dev, bad))
    sample = dev[:40]

    def row(d, hit):
        return dict(
            case_id=d["case_id"],
            scenario_id=d["scenario_id"],
            stratum=str(d["slot"]),
            hit=hit,
            G=float(hit),
            failure_category="COMPLETED_HIT" if hit else "COMPLETED_MISS",
        )

    old = [row(x, False) for x in sample]
    new = [row(x, True) for x in sample]
    rule = dict(min_net_hits=1, confidence=0.95, replicates=300, bootstrap_seed=17)
    decision = compare(old, new[::-1], sample, rule=rule)
    assert decision["accepted"] and decision["clusters"] == 20 and decision["gains"] == 40
    assert transition(2, "guarded", 1, decision) == (2, "ACCEPT")
    assert transition(2, "guarded", 1, compare(old, old, sample, rule=rule)) == (1, "RETAIN_PARENT")
    rejected(lambda: compare(old, new[:-1], sample, rule=rule))
    rejected(lambda: e.validate_manifest(sample + [sample[0]], ["relabel"]))
    rejected(lambda: e.validate_manifest([dict(sample[0], slot=1)] + sample[1:], ["student"]))
    half = new.copy()
    half[::2] = old[::2]
    assert "0_HITS_DECREASED" in compare([new[0]] + old[1:], half, sample, rule=rule)["reasons"]
    g.persistence([old, new], sample)
    led = DevelopmentLedger(sample, experiment="check", arm="fixed")
    led.add(
        old, generation=1, cohort_sha256=c.content_hash(sample), model_sha256="x", current_generation=1
    )
    items = [
        dict(
            case_id=x["case_id"],
            fold="holdout" if x["case_id"][:-2] in held else "fit",
            statuses=[],
            failure_category="CERTIFICATION_REJECTED",
        )
        for x in cases
    ]
    agg = g.summarize_labels(items)
    assert agg["by_fold"]["fit"]["visits"] == 600 and agg["by_fold"]["holdout"]["visits"] == 200
    items[0]["fold"] = "holdout"
    rejected(lambda: g.summarize_labels(items))
    from app.stratify import scores

    data = [row(x, x["support_band"] == "A") for x in dev]
    metric = scores(data[::-1], dev)
    assert metric["hits"] == 400 and metric["stratified"] == 0.5 and 0.0845 < metric["window"] < 0.0847
    rejected(lambda: scores(data[:-1], dev))
    rejected(lambda: scores(data[:-1] + [data[0]], dev))
    assert scores([row(x, False) for x in dev], dev)["window"] == 0
    print("PASS ABC denominator and window weights")
    print(
        "PASS neutral adapter: both arms, holdout, leakage, replay, pairing, slot veto, failed labels and ledger"
    )


if __name__ == "__main__":
    main()
