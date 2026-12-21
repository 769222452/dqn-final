"""Check grouped uncertainty, pairing and separation of support annotations."""

import itertools
import pytest
from app.l2_report import paired, stratified


def panel():
    cases, fixed, morph = [], [], []
    for block in range(40):
        for pair, xy in enumerate(itertools.combinations(range(5), 2)):
            for slot, x in enumerate(xy):
                seed = 10*block+pair
                cid = f"p_{seed}_{slot}"
                cases.append(dict(case_id=cid, scenario=dict(seed=seed),
                                  target=dict(range_km=1800+block, speed_mps=1250+x)))
                for rows, hit in [(fixed,block>=20), (morph,block<20)]:
                    rows.append(dict(case_id=cid,hit=hit,G=float(hit),failure_category="COMPLETED_HIT" if hit else "COMPLETED_MISS"))
    return cases, fixed, morph


def test_bootstrap_whole_groups_not_rows():
    cases, fixed, morph = panel()
    result = paired(fixed, morph, cases)
    assert result["gains"] == result["losses"] == 400
    assert result["delta_hit"] == result["delta_G"] == 0
    lo, hi = result["hit_ci"]
    assert lo < -.2 and hi > .2 and result["hit_ci"] == result["G_ci"]
    assert result == paired(fixed, morph, cases)
    assert paired(fixed, fixed, cases)["hit_ci"] == [0., 0.]


def test_invalid_pair_or_group():
    cases, fixed, morph = panel()
    with pytest.raises(ValueError, match="unpaired"):
        paired(fixed, morph[::-1], cases)
    with pytest.raises(ValueError, match="denominator"):
        paired(fixed[:4], morph[:4], cases[:4])
    assert paired(fixed[:4], morph[:4], cases[:4], smoke=True)["hit_ci"] is None
    cases[0]["target"] = cases[1]["target"]
    with pytest.raises(ValueError, match="crossed"):
        paired(fixed, morph, cases)


def test_band_annotations_do_not_change_manifest():
    cases, fixed, _ = panel()
    keys = {c["case_id"]:"core" if i<400 else "explore" for i,c in enumerate(cases)}
    stat = stratified(fixed, cases, keys)
    assert stat["n"]==800 and stat["bands"]["core"]["hits"]==0 and stat["bands"]["explore"]["hits"]==400
    assert all("support_band" not in c for c in cases)
