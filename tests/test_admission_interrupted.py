"""Restart at the atomic JSONL/index boundary. No simulation or worker processes."""

import gzip

import pytest

from experiments.v4r.paired_admission_20261216 import batches as b


def interrupted(tmp_path, monkeypatch, method, fault=None):
    name = "round_00" if method == b.LABEL else "development_v01"
    actor = None if method == b.LABEL else "candidate"
    cases = [dict(case_id=f"c_{s}", scenario_id="s") for s in "FM"]
    folder = tmp_path / "morph" / name
    files = folder / "records"
    files.mkdir(parents=True)
    binding = dict(binding="bound")
    if fault != "binding":
        b.save(folder / "binding.json", binding)
    rows = []
    for i, case in enumerate(cases):
        r = dict(
            case,
            method=method,
            hit=False,
            G=-1.0,
            t_end=7.0,
            failure_category="CERTIFICATION_REJECTED",
            n_switches=0,
            wall_s=1.0 + i,
            controller=dict(kind=method, policy_sha256=actor),
        )
        data = dict(row=r, case_sha256=b.content_hash(case), batch="bound")
        encoded = b.encode(dict(data=data, sha256=b.sha(b.encode(data))))
        blob = gzip.compress(encoded, mtime=0)
        rows.append(dict(r, record_sha256=b.sha(blob)))
        if i == 1 and fault == "missing":
            continue
        if i == 1 and fault == "digest":
            # Valid inner record, same row, different compressed bytes.
            blob = gzip.compress(encoded, mtime=1)
        if i == 1 and fault == "swapped":
            blob = (files / "c_F.json.gz").read_bytes()
        (files / (case["case_id"] + ".json.gz")).write_bytes(blob)
    if fault == "extra":
        (files / "duplicate.json.gz").write_bytes(blob)
    if fault == "row":
        rows[1]["wall_s"] += 1.0
    if fault == "duplicate":
        rows[1] = rows[0]
    if fault == "partial":
        rows.pop()
    b.atom(folder / "flights.jsonl", b"".join(b.encode(r) + b"\n" for r in rows))

    def prepare(root, meta, batch, mode, cohort, policy):
        dst = root / batch
        b.save(dst / "binding.json", binding)
        return [(root.name, str(dst), mode, c, "bound", actor) for c in cohort]

    def validate(data, case, mode, model, morph):
        assert data["row"]["case_id"] == case["case_id"]
        assert mode == method and actor == model and morph

    def audit(seq, methods, cohort, cfg):
        assert methods == [method] and cohort == cases
        assert seq == rows or fault
        return dict(status="VALID", errors=[], expected=len(cases))

    monkeypatch.setattr(b, "prepare", prepare)
    monkeypatch.setattr(b, "validate_record", validate)
    monkeypatch.setattr(b.audit, "audit_rows", audit)
    monkeypatch.setattr(b, "progress", lambda *a, **kw: None)
    monkeypatch.setattr(
        b, "ProcessPoolExecutor", lambda **kw: pytest.fail("unexpected worker launch")
    )

    def resume():
        # A pending sibling must not launch before a conflicting published batch is checked.
        models = {"fixed": actor, "morph": actor} if fault else {"morph": actor}
        return b.run_batch(tmp_path, {"workers": 1}, name, method, cases, models)

    return resume, folder, rows


@pytest.mark.parametrize("mode", [b.LABEL, b.NET])
def test_seal_interrupted_publication_without_resubmission(tmp_path, monkeypatch, mode):
    resume, folder, rows = interrupted(tmp_path, monkeypatch, mode)
    files = [folder / "flights.jsonl", *sorted((folder / "records").iterdir())]
    before = [p.read_bytes() for p in files]
    assert resume() == {"morph": rows}
    index = folder / "index.json"
    assert b.read(index) == dict(
        binding="bound",
        records=[b.receipt(row) for row in rows],
        flights_sha256=b.file_sha256(folder / "flights.jsonl"),
        timing=b.latency(rows),
    )
    original = index.read_bytes()
    assert resume() == {"morph": rows}
    assert original == index.read_bytes()
    assert [p.read_bytes() for p in files] == before


@pytest.mark.parametrize(
    "fault", ["binding", "missing", "extra", "swapped", "digest", "row", "duplicate", "partial"]
)
def test_interrupted_batch_fails_closed_before_other_workers(tmp_path, monkeypatch, fault):
    resume, folder, _ = interrupted(tmp_path, monkeypatch, b.NET, fault)

    def snapshot():
        return {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}

    before = snapshot()
    with pytest.raises(
        ValueError, match="interrupted batch|record integrity|missing batch binding"
    ):
        resume()
    assert snapshot() == before
    assert not (folder / "index.json").exists()
