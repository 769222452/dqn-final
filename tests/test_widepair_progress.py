"""Local-only regression tests for the wide-pair status reader."""
import hashlib
import json

import pytest

from experiments.v4r.paired_review_20261215 import progress


def row(site=0, method="fixed", **changes):
    d, v = (1500 + site // 41 * 20, 1050 + site % 41 * 20) if site < 2501 else (2112.0, 1200.0)
    r = dict(case_id=f"wide_{site:04d}_W", site=site, scenario_id=f"L2_{120000 + site}",
             method=method, rep=0, panel="grid" if site < 2501 else "dense", zone="both",
             model_sha256=progress.MODELS[method],
             trace_sha256=hashlib.sha256(f"{site} {method}".encode()).hexdigest(),
             target_range_km=d, target_speed_mps=v, range_km=d, V_end=v, h_end=30000.,
             dD_km=0., dV_mps=0., G=1., hit=True, failure_category="COMPLETED_HIT",
             reason="END", t_end=1200., min_margin=0.2, physical_violation=False,
             n_switches=0, wall_s=10., inference_s=0.1, ocp_attempts=0)
    return dict(r, **changes)


def write(folder, job, *rows):
    path = folder / f"progress-{job}.jsonl"
    path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    return path


def test_resume_numeric_job_order_partial_denominators_and_solver_coverage(tmp_path):
    first = row(0, "morph", ocp_attempts=2)
    fixed = row(0, ocp_attempts=1, oracle_solver_calls={"pre": 1, "post": 1})
    refused = row(1, "morph", hit=False, G=-4., t_end=999., reason="NOT_CERTIFIED",
                  failure_category="CERTIFICATION_REJECTED")
    violation = row(2501, min_margin=-0.1, hit=False, G=-4., reason="TRUTH_VIOLATION",
                    physical_violation=True, failure_category="PHYSICAL_CONSTRAINT_VIOLATION",
                    oracle_solver_calls={"pre": 0, "post": 0})
    write(tmp_path, 10, dict(reversed(list(first.items()))), fixed, violation)
    file = write(tmp_path, 2, first, refused)
    file.write_bytes(file.read_bytes().replace(b"\n", b"\r\n"))
    assert progress.load_progress(tmp_path) == [first, refused, fixed, violation]
    result = progress.status(tmp_path)
    assert result["status"] == "PARTIAL"
    assert result["all_pairs"] == dict(planned_pairs=5000, paired=1, observed_rows=4,
                                       unpaired_by_method={"fixed": 1, "morph": 1}, unseen=4997,
                                       both_hit=1, neither_hit=0, fixed_only_hit=0, morph_only_hit=0)
    assert result["panels"]["dense"]["planned_pairs"] == 2499
    assert result["panels"]["grid"]["paired"] == 1
    f, m = (result["observed_arms"][k] for k in ("fixed", "morph"))
    assert f["categories"]["PHYSICAL_CONSTRAINT_VIOLATION"] == 1
    assert m["categories"]["CERTIFICATION_REJECTED"] == 1
    assert m["ocp_attempt_events"] == 2 and m["solver_calls"] is None
    assert f["ocp_attempt_events"] == 1 and f["solver_calls"] == {"pre": 1, "post": 1}
    assert not result["engineering_error_files"]


def test_reuse_only_for_unchanged_rows_in_different_logs(tmp_path):
    write(tmp_path, 1, row(), row())
    with pytest.raises(ValueError, match="duplicate within job"):
        progress.load_progress(tmp_path)
    write(tmp_path, 1, row())
    write(tmp_path, 2, row(wall_s=20.))
    with pytest.raises(ValueError, match="conflicting resumed"):
        progress.load_progress(tmp_path)
    write(tmp_path, 2, row(0, "morph", zone="outside"))
    with pytest.raises(ValueError, match="wrong pairing"):
        progress.load_progress(tmp_path)


@pytest.mark.parametrize("suffix", [
    b'{"unfinished":', json.dumps(row(1)).encode(), b"\n", b"broken\n",
    b'{"x":1,"x":2}\n', b'{"x":NaN}\n', b'{"x":1e999}\n', b"\xff\n",
])
def test_corruption_is_not_a_partial_success(tmp_path, suffix):
    log = write(tmp_path, 1, row())
    log.write_bytes(log.read_bytes() + suffix)
    with pytest.raises(ValueError, match="partial final line" if not suffix.endswith(b"\n") else "invalid JSON"):
        progress.load_progress(tmp_path)


def test_incomplete_line_is_explicit_and_private(tmp_path, capsys):
    log = write(tmp_path, 5, row())
    log.write_bytes(log.read_bytes() + b'{"secret":')
    assert progress.main([str(tmp_path)]) == 2
    output = capsys.readouterr()
    assert not output.out and "job 5 line 2 partial final line" in output.err
    assert "secret" not in output.err


@pytest.mark.parametrize("patch", [
    {"model_sha256": "0" * 64}, {"experiment": "wrong"}, {"case_id": "not-current"},
    {"scenario_id": "L2_120001"}, {"rep": False}, {"panel": "dense"},
    {"target_range_km": 1505}, {"physical_violation": True}, {"hit": 1},
    {"failure_category": "ENGINEERING_EXCEPTION"}, {"reason": "NOT_CERTIFIED"},
    {"ocp_attempts": True}, {"oracle_solver_calls": {"pre": 1}}, {"n_switches": 1},
    {"dD_km": -1}, {"G": 0}, {"t_end": 1197},
])
def test_invalid_historical_row(tmp_path, patch):
    write(tmp_path, 7, dict(row(), **patch))
    with pytest.raises(ValueError):
        progress.load_progress(tmp_path)


def test_identity_and_manifest_recomputed_when_supplied(tmp_path, monkeypatch):
    data = [{"zone": "both", "target": {"range_km": 1500, "speed_mps": 1050}}]
    identity = {"run": "fixture"}
    for name, obj in (("EXPERIMENT", identity), ("CASES_SHA256", data)):
        monkeypatch.setattr(progress, name, hashlib.sha256(progress._canonical(obj)).hexdigest())
    write(tmp_path, 7, row())
    meta = tmp_path / "identity.json"
    meta.write_text(json.dumps(dict(identity, id=progress.EXPERIMENT)))
    manifest = tmp_path / "cases.json"
    manifest.write_text(json.dumps(data))
    assert progress.load_progress(tmp_path) == [row()]
    write(tmp_path, 7, row(zone="outside"))
    with pytest.raises(ValueError, match="manifest mismatch"):
        progress.load_progress(tmp_path)
    manifest.write_text("[]")
    with pytest.raises(ValueError, match="wrong manifest"):
        progress.load_progress(tmp_path)
    meta.write_text(json.dumps({"id": progress.EXPERIMENT, "run": "changed"}))
    with pytest.raises(ValueError, match="identity"):
        progress.load_progress(tmp_path)


def test_worker_and_driver_errors_are_not_scientific_outcomes_or_printed(tmp_path, capsys):
    assert progress.status(tmp_path)["status"] == "NO_PROGRESS"
    worker = tmp_path / "results" / "errors"
    worker.mkdir(parents=True)
    (worker / "sensitive-file.json").write_text(json.dumps({"error": "sensitive-key"}))
    driver = tmp_path / "error-2.json"
    driver.write_text(json.dumps({"experiment": progress.EXPERIMENT, "traceback": "sensitive-token"}))
    assert progress.main([str(tmp_path)]) == 1
    output = capsys.readouterr()
    assert "sensitive" not in output.out + output.err
    result = json.loads(output.out)
    assert result["status"] == "ENGINEERING_ERROR"
    assert result["engineering_error_files"] == {"worker": 1, "driver": 1}
    assert result["all_pairs"]["observed_rows"] == 0
    driver.write_text(json.dumps({"experiment": "wrong", "error": "sensitive-key"}))
    assert progress.main([str(tmp_path)]) == 2
    output = capsys.readouterr()
    assert not output.out and "sensitive" not in output.err
