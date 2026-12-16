import numpy as np
import pytest
from experiments.v4r.crossdiag_20261216.stats import (
    decompose, paired_interval, holdouts, comparison, label_summary, interaction, grid_stats)
from experiments.v4r.crossdiag_20261216.audit import first_period


@pytest.mark.parametrize("y,expected",[
    ([[0,0],[1,1]],[1,0,0]),
    ([[0,1],[0,1]],[0,1,0]),
    ([[0,1],[1,0]],[0,0,1]),
    ([[0,0],[0,0]],None),
])
def test_factors(y,expected):
    assert decompose(y)["shares"]==expected


def test_unknown():
    with pytest.raises(ValueError):
        decompose([[1,np.nan],[0,1]])
    with pytest.raises(ValueError):
        grid_stats([])
    with pytest.raises(ValueError):
        paired_interval(np.zeros((8,7)),grid=True)


def test_draws_are_paired_and_stratified():
    y=np.zeros((8,8))
    y[:4]=1
    assert paired_interval(y,grid=True)==[.5,.5]
    y=np.tile(np.arange(8),(8,1))
    assert paired_interval(y,grid=True)==paired_interval(y[:4],grid=True)
    assert [holdouts(y)[g]["n"] for g in ("core","target","environment","both")]==[36,12,12,4]


def test_sequence_effect():
    p=dict(SS=dict(G=0),TS=dict(G=1),ST=dict(G=.5),TT=dict(G=-1))
    assert interaction(p)==-2.5


def test_keep_denominators():
    a,b,c=dict(hit=False,G=-4),dict(hit=True,G=1),dict(hit=False,G=-2)
    rows=[dict(S=a,T=b),dict(S=b,T=c),dict(S=a,T=a),dict(S=b,T=b,comparable=False)]
    out=comparison(rows,"S","T")
    assert out["expected"]==4 and out["n"]==3 and out["hits_net"]==0
    assert out["rescue"]==out["loss"]==out["both_failed_equal"]==1


def test_missing_is_unknown():
    label=dict(case="k",status="FEASIBLE_HOLD",eligible=True,clipped=False,
               norm_rmse=.2,evaluated=False,different_execution=None,delta_G=None)
    result=label_summary([label])
    assert result["untested"]==1 and result["gain"] is None
    with pytest.raises(ValueError):
        label_summary([dict(label,delta_G=0)])
    with pytest.raises(ValueError):
        label_summary([dict(label,different_execution=False)])


def test_failed_first_decision_kept():
    r=dict(steps=[[0,0,1,2,3,4,5,6,7,8,9,10,"NOT_CERTIFIED"]],plans=[1],requests=[1],execution=[2])
    leg=dict(states=[[0,1,2,3,4,9,"NOT_CERTIFIED"]],plans=[1],requests=[1],execution=[2])
    assert first_period(r,leg)==[]
    assert first_period(r,dict(leg,execution=[3]))==["execution"]


def test_historical_distribution_and_disjointness():
    from experiments.v4r.paired_admission_20261216.contract import CFG
    from experiments.v4r.crossdiag_20261216.distribution import distribution
    from experiments.v4r.crossdiag_20261216.design import make_cases
    from target_rl.v4r.paired_design import design, TRAIN
    cases,_=design(CFG,TRAIN[17],"collect")
    groups={c["case_id"]:dict(scenario=c["scenario_id"],stratum=c["case_id"][-1]) for c in cases}
    new=[dict(scenario=c["scenario_id"],range_target=c["target"]["range_km"],
              speed_target=c["target"]["speed_mps"]) for c in make_cases(CFG,cases)]
    stats,coords=distribution(CFG,groups,new)
    assert len(coords)==800 and stats["distinct_scenarios"]==400
    assert stats["any_proximity"]==sum(t["near_fixed_endpoint"] or t["near_morph_endpoint"]
                                        for t in coords.values())
    assert stats["empirical"]["fixed"]["vertices"]==15
    assert stats["empirical"]["morph"]["vertices"]==9
    new[0]["scenario"]=cases[0]["scenario_id"]
    with pytest.raises(ValueError,match="overlap"):
        distribution(CFG,groups,new)


def test_deduplicate_without_adding():
    from experiments.v4r.crossdiag_20261216.lineage import group_stats
    rows=[dict(hard=False,panel=False,group117=False,fold="fit",r0_teacher="COMPLETED_MISS",
               baseline_outcome="COMPLETED_MISS",evaluated=0,initial_fit_matches=0,matched_corrections=0,
               accepted_corrections=0,initial_alternative_outcome=None,correction_alternative_outcome=None)
          for _ in range(800)]
    rows[0].update(evaluated=2,initial_alternative_outcome="COMPLETED_HIT",
                   correction_alternative_outcome="COMPLETED_HIT")
    z=group_stats(rows)["all"]
    assert z["local_pairs"]==2 and z["cases_any_evaluated_rescue"]==z["cases_paired"]==1


def test_missing_is_not_a_comparable_pair():
    rows=[dict(comparable=False,SS=dict(G=0,hit=False),TT=dict(G=1,hit=True))]
    pair=comparison(rows,"SS","TT")
    assert pair["expected"]==1 and pair["n"]==0
    assert pair["gain"] is None and pair["gain_ci"] is None


def test_crossed_common_completed_does_not_redefine_main_denominator():
    def row(hit,category,g):
        return dict(hit=hit,failure_category=category,G=g,dD_km=0,dV_mps=0,
                    min_margin=1,n_switches=0,wall_s=1)
    ok=row(True,"COMPLETED_HIT",1)
    stopped=row(False,"CERTIFICATION_REJECTED",-4)
    pairs=[dict(target=f"{i}",environment=j,stratum="F" if i<4 else "M",SS=ok,
                TT=stopped if i==0 else ok) for i in range(8) for j in range(8)]
    result=grid_stats(pairs)["all"]
    assert result["TT"]["n"]==64 and result["TT"]["hits"]==56
    assert result["completed_together"]["SS"]["n"]==56
    assert result["students_only"]=={"CERTIFICATION_REJECTED":8}
    assert result["TT_minus_SS"]["rate_change"]==-.125
