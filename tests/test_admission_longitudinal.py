"""Only compact synthetic records. No simulator or model fitting."""

import csv
import io
from copy import deepcopy

import pytest

from experiments.v4r.paired_admission_20261216.longitudinal import DevelopmentLedger
from target_rl.plan_identity import content_hash


def manifest():
    return [
        dict(
            case_id=f"a_{n}_{label}",
            scenario_id=f"s{n}",
            scenario=dict(dv=dv),
            target=dict(name=f"t{n}{label}", range_km=1.0, speed_mps=3.0),
        )
        for n, dv in enumerate((-1, 0))
        for label in "FM"
    ]


def ledger(**kwargs):
    return DevelopmentLedger(manifest(), experiment="ex", arm="fixed", **kwargs)


def records(states):
    categories = {
        "Y": "COMPLETED_HIT",
        "N": "COMPLETED_MISS",
        "P": "PHYSICAL_CONSTRAINT_VIOLATION",
        "R": "CERTIFICATION_REJECTED",
        "E": "EXECUTION_REJECTED",
        "D": "AERODYNAMIC_MODEL_DOMAIN_EXIT",
    }
    return [
        dict(c, hit=s == "Y", G=float(s == "Y"), failure_category=categories[s])
        for c, s in zip(manifest(), states, strict=True)
    ][::-1]  # input order is immaterial


def push(book, n, states, current):
    book.add(
        records(states),
        generation=n,
        model_sha256=f"model-{n}",
        current_generation=current,
        cohort_sha256=content_hash(manifest()),
    )


def test_separate_selected_and_candidate_history_no_fake_streak_on_retention():
    book = ledger()
    push(book, 1, "YNNN", 1)
    push(book, 2, "NYYN", 1)
    retained = book.last["current"]
    assert retained["reused"] and retained["model_generation"] == 1
    assert retained["first_time"] is None and retained["lost"] is None
    assert retained["hits"] == retained["ever_hit"] == 1
    assert book.last["candidate"]["ever_hit"] == 3
    push(book, 3, "YYNY", 3)
    a, c = book.last["current"], book.last["candidate"]
    assert (a["first_time"], a["recovered"], a["lost"], a["net"]) == (2, 0, 0, 2)
    assert (c["first_time"], c["recovered"], c["lost"], c["net"]) == (1, 1, 1, 1)
    assert (a["ever_hit"], c["ever_hit"]) == (3, 4)
    assert a["model_generation"] == c["generation"] == 3
    rows = list(
        csv.DictReader(io.StringIO(book.tables()["development_cases.csv"].decode("utf-8-sig")))
    )
    series = [
        (r["generation"], r["streak"])
        for r in rows
        if r["timeline"] == "current" and r["case_id"] == "a_0_F"
    ]
    assert series == [("1", "1"), ("3", "2")]


def test_strata_are_nested_and_failures_in_denominator():
    book = ledger(track_current=False)
    push(book, 1, "PRDE", None)
    assert set(book.last) == {"candidate"}
    all_cells = book.last["candidate"]
    assert all_cells["n"] == all_cells["never_hit"] == 4
    assert all_cells["scenarios"] == 2
    assert all_cells["gains"] is None and all_cells["first_time"] == all_cells["hits"] == 0
    for r in records("PRDE"):
        assert all_cells[r["failure_category"]] == 1
    assert len(book.progress) == 9
    f = next(r for r in book.progress if r["stratum"] == "F" and r["dv_group"] == "negative")
    assert f["n"] == f["PHYSICAL_CONSTRAINT_VIOLATION"] == 1
    m = next(r for r in book.progress if r["stratum"] == "M" and r["dv_group"] == "nonnegative")
    assert m["n"] == m["EXECUTION_REJECTED"] == 1
    push(book, 2, "YNNY", None)
    assert book.last["candidate"]["first_time"] == 2
    with pytest.raises(ValueError, match="admission"):
        push(book, 3, "NNNN", 3)


def test_streak_uses_only_the_past_and_complete_stratum_denominators():
    book = ledger()
    for n, states in enumerate(["YNNN", "YNNN", "YNNN", "YYNN", "YYNN", "YYYN", "NPNY"], 1):
        push(book, n, states, n)
    last = book.last["candidate"]
    for group in ("1_2", "3_5", "6plus"):
        assert last[f"previous_hits_{group}"] == last[f"lost_{group}"] == 1
    assert (last["first_time"], last["lost"], last["net"]) == (1, 3, -2)
    assert last["never_hit"] == 0


def test_failure_closed_on_duplicate_invalid_or_misaligned_records():
    book = ledger()
    push(book, 1, "NYNN", 1)
    attrs = dict(
        generation=2,
        model_sha256="v2",
        current_generation=2,
        cohort_sha256=content_hash(manifest()),
    )
    rows = records("YNNY")
    wrong_manifest = manifest()
    wrong_manifest[0]["target"]["range_km"] += 1
    with pytest.raises(ValueError, match="cohort"):
        book.add(rows, **dict(attrs, cohort_sha256=content_hash(wrong_manifest)))
    with pytest.raises(ValueError, match="repeated"):
        push(book, 1, "NNNN", 1)
    with pytest.raises(ValueError, match="missing"):
        push(book, 3, "NNNN", 3)
    with pytest.raises(ValueError, match="checkpoint"):
        push(book, 2, "NNNN", 3)
    for malformed in [
        rows[:-1],
        rows + rows[:1],
        [*rows[:-1], dict(rows[-1], target=wrong_manifest[0]["target"])],
        [*rows[:-1], dict(rows[-1], scenario=dict(dv=0))],
        [*rows[:-1], dict(rows[-1], arm="morph")],
        [*rows[:-1], dict(rows[-1], experiment="other")],
        [*rows[:-1], dict(rows[-1], cohort_sha256="other")],
        [*rows[:-1], dict(rows[-1], hit=False)],
        [*rows[:-1], dict(rows[-1], G=float("nan"))],
        [*rows[:-1], dict(rows[-1], controller={"policy_sha256": "not-v2"})],
    ]:
        with pytest.raises(ValueError):
            book.add(malformed, **attrs)
    assert book.generation == 1
    book.add(rows, **attrs)
    assert book.generation == 2


def test_crossed_training_panel_is_never_a_fixed_development_cohort():
    crossed = [dict(c, cross_group_id="other") for c in manifest()]
    with pytest.raises(ValueError, match="crossed"):
        DevelopmentLedger(crossed, experiment="ex", arm="fixed")


def test_missing_speed_is_not_classified_as_zero():
    old = manifest()
    for c in old:
        del c["scenario"]
    compact = DevelopmentLedger(old, experiment="ex", arm="fixed")
    rows = records("NNYY")
    for r in rows:
        del r["scenario"]
    compact.add(
        rows, generation=1, current_generation=1, cohort_sha256=content_hash(old), model_sha256="m"
    )
    assert {r["dv_group"] for r in compact.progress} == {"all", "unavailable"}
    half = deepcopy(old)
    for c in half[:2]:
        c["scenario"] = dict(dv=1)
    with pytest.raises(ValueError, match="offset"):
        DevelopmentLedger(half, experiment="ex", arm="fixed")
