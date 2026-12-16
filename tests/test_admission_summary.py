from copy import deepcopy

import pytest

from experiments.v4r.paired_admission_20261216 import multi_seed
from experiments.v4r.paired_admission_20261216.batches import save
from experiments.v4r.paired_admission_20261216.contract import RULES, SEEDS
from target_rl.plan_identity import content_hash, file_sha256


def fixture(root, seed, variant="guarded"):
    meta = dict(
        seed=seed,
        variant=variant,
        design=dict(name="paired-admission-cells-v1", dev="common", gate=["shared"], fit_seed=seed),
        test_access=False,
        rules=RULES,
    )
    meta["id"] = content_hash(meta)
    selected = {}
    report = dict(seed=seed, variant=variant, test_used=False, experiment=meta["id"], arms={})
    for arm in ("fixed", "morph"):
        hits = 200 + seed + (300 if arm == "morph" else 0)
        selected[arm] = dict(
            current=dict(generation=2, development_hits=hits), generation=8, stop="EMPIRICALLY_STABLE"
        )
        report["arms"][arm] = dict(
            selection=deepcopy(selected[arm]),
            development=dict(cases=800, hits=hits, mean_G=0.3, failure_categories={}),
        )
    save(root / "identity.json", meta)
    save(root / "paired_development.json", report)
    save(
        root / "done.json",
        dict(
            experiment=meta["id"],
            status="COMPLETE",
            selected=selected,
            flights=48000,
            test_used=False,
            files={f: file_sha256(root / f) for f in ["identity.json", "paired_development.json"]},
        ),
    )
    return root


def test_five_seeds_are_matched_and_not_pooled(tmp_path):
    folders = [fixture(tmp_path / str(s), s) for s in SEEDS]
    result = multi_seed.collect(folders[::-1])
    assert result["development_scenarios"] == 400 and result["development_cases_per_seed"] == 800
    assert result["summary"]["paired_delta"]["mean"] == pytest.approx(0.375)
    assert result["summary"]["fixed"]["between_seed_sample_sd"] > 0
    assert [r["seed"] for r in result["seeds"]] == list(SEEDS)
    with pytest.raises(ValueError, match="duplicate"):
        multi_seed.collect(folders + [folders[0]])
    with pytest.raises(ValueError, match="five"):
        multi_seed.collect(folders[1:])
    with pytest.raises(ValueError, match="incompatible"):
        multi_seed.collect(folders[1:] + [fixture(tmp_path / "extra", SEEDS[0], "fresh")])
    with pytest.raises(ValueError, match="disagree"):
        multi_seed.collect([fixture(tmp_path / "mislabeled", SEEDS[0], "crossed")])
    save(folders[2] / "paired_development.json", {}, True)
    with pytest.raises(ValueError, match="changed"):
        multi_seed.collect(folders)
