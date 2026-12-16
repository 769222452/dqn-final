"""Small synthetic archives, with no access to any experimental machine."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

from experiments.v4r.paired_admission_20261216 import replay as R


def test_export_verifies_both_levels_before_reading(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    file = tmp_path / "data/meta.json.gz"
    file.write_bytes(gzip.compress(b"{}"))
    manifest = tmp_path / "cohorts.sha256"
    manifest.write_bytes(
        (hashlib.sha256(file.read_bytes()).hexdigest() + "  data/meta.json.gz\n").encode()
    )
    with pytest.raises(ValueError, match="unrecognized export manifest"):
        R._export(tmp_path)
    monkeypatch.setattr(R, "MANIFEST_SHA", hashlib.sha256(manifest.read_bytes()).hexdigest())
    assert R._export(tmp_path) == {"meta": {}}
    file.write_bytes(gzip.compress(b'{"x":1}'))
    with pytest.raises(ValueError, match="changed export"):
        R._export(tmp_path)


@pytest.fixture
def archive(monkeypatch):
    protocol = json.loads(Path(R.__file__).with_name("protocol.json").read_bytes())
    ref = protocol["reference"]
    meta = dict(
        commit=ref["source_commit"], experiment=ref["experiment"], cohorts={}, models=[], batches=[]
    )
    files = {"meta": meta}
    for split, start in [("train", 130000), ("dev", 140000)]:
        members = [[f"ld_{i}_{s}", f"L2_{i}", i, s] for i in range(start, start + 400) for s in "FM"]
        meta["cohorts"][split] = [R.COHORTS[split], members]
    for arm in R.ARMS:
        for n in range(1, 11):
            won = n in (ref[arm]["generation"], 10)
            category = "COMPLETED_HIT" if won else "COMPLETED_MISS"
            score = int(won)
            summary = dict(
                seed=17,
                experiment=ref["experiment"],
                generation=n,
                model_sha256=ref[arm]["sha256"],
                file_sha256="outer",
                morph=arm == "morph",
                collection_sha256="idx",
                development_sha256="idx",
                development_mean_G=score,
                development_hits=score * 800,
                collection_categories={category: 800},
                development_categories={category: 800},
            )
            meta["models"].append(
                [arm, n, "outer", summary if n < 10 else None, {"sha256": ref[arm]["sha256"]}]
            )
            for split, i, name in [
                ("train", n - 1, f"round_{n - 1:02}"),
                ("dev", n, f"development_v{n:02}"),
            ]:
                ids = [m[0] for m in meta["cohorts"][split][1]]
                partial = i == 10
                k = 796 if partial and arm == "morph" else 800
                files[arm + "_" + name] = [[cid, category, score, 0, 0, 1, 0, 0, 0] for cid in ids[:k]]
                meta["batches"].append(
                    dict(
                        arm=arm,
                        index=i,
                        split=split,
                        n=k,
                        missing=ids[k:],
                        source={"unindexed": True} if partial else {"index": "idx"},
                    )
                )
    monkeypatch.setattr(R, "_export", lambda _: files)
    return files


def test_descriptive_only_no_v10_selection(tmp_path, archive, monkeypatch):
    dest = tmp_path / "new"
    monkeypatch.setattr(
        sys, "argv", ["replay", "--archive", str(tmp_path / "source"), "--out", str(dest)]
    )
    R.main()
    report = json.loads((dest / "replay.json").read_bytes())
    assert report["descriptive_only"] and not report["test_access"]
    for arm, gen in [("fixed", 6), ("morph", 8)]:
        side = report["arms"][arm]
        assert side["reference"]["generation"] == gen and side["reference"]["file_sha256"] == "outer"
        assert len(side["generations"]) == 9 and len(side["adjacent"]) == 8
        assert side["persistence"]["mixed"] == 800
        assert side["development_timing"]["worker_seconds"] == 7200
        assert side["collection_timing"]["n"] == 8000
        assert all(
            "accepted" not in row and row["rule"]["confidence"] == 0.95 for row in side["adjacent"]
        )
    pending = report["arms"]["morph"]["unclosed"]
    assert pending["hit_count_bounds"] == [796, 800] and len(pending["missing_ids"]) == 4
    assert not report["arms"]["fixed"]["unclosed"]["generation_closed"]
    with pytest.raises(SystemExit):
        R.main()  # no overwrite


def test_refuses_writing_inside_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["replay", "--archive", str(tmp_path), "--out", str(tmp_path / "dir" / "unsafe.json")],
    )
    with pytest.raises(SystemExit):
        R.main()
    assert not (tmp_path / "dir").exists()


@pytest.mark.parametrize("mutation", ["experiment", "cohort", "model", "case", "partial"])
def test_wrong_binding_or_case_rejected(tmp_path, archive, mutation):
    meta = archive["meta"]
    if mutation == "experiment":
        meta["experiment"] = "different"
    elif mutation == "cohort":
        meta["cohorts"]["dev"][0] = "wrong"
    elif mutation == "model":
        meta["models"][0][4]["sha256"] = "outer"
    elif mutation == "case":
        archive["fixed_round_00"][0][0] = archive["fixed_round_00"][1][0]
    elif mutation == "partial":
        archive["fixed_development_v01"].pop()
    with pytest.raises(ValueError):
        R.replay(tmp_path)
