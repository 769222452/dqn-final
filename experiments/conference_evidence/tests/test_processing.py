"""Synthetic fixtures only. Never invoke flight, optimization, or network fitting."""
import copy
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evidence import (BASE, COMMON, boundary, compare_groups, fixed_geometry,
                      prefix, segment, trace_tables, validate_manifest, validation_summary, write)


LIMITS={'dynamic_pressure_pa_max':80000,'heat_proxy_wm2_max':2e6,'load_factor_g_max':3,
        'altitude_m':[20000,80000],'velocity_mps':[800,6000],'gamma_rad':[-.35,.35],
        'alpha_rad':[-.035,.21],'alpha_rate_radps':.087}


def steps(end=600):
    result=[]
    for t in range(0,end,3):
        c=dict(x=[40000.,2000.,0.,t*2.],t=float(t),source=0,target=0,fraction=1.,rate=0.)
        result.append(dict(t_start_s=float(t),t_end_s=float(t+3),range_m=(t+3)*2.,pre_context=c,
            post_context=dict(c,x=[40000.,2000.,0.,(t+3)*2.],t=float(t+3)),transition_started=False,
            plant={'alpha':[.05]*6},quantities_start=[[10000.,100.,1.,6.,.03,.003,100.,1000.]]*6,
            action=1,requested_action=1,channel='FAST_APPROXIMATE',refusals=[]))
    return result


def summary(end=600):return dict(t_end_s=end,completed=False,stop='EXTERNAL_INTERRUPT',range_km=end*.002)


def window(st,end,start=0,finish=300):
    states,slots,_=trace_tables(st,['G42'],9.80665,6371000.)
    return segment(st,summary(end),start,finish,LIMITS,9.80665,6371000.,states,slots)


def case(group,sid='s1',seed=None):
    r={k:'SYNTHETIC_FIXTURE_'+k for k in COMMON}
    r.update(case_id=group+'_'+sid,group=group,scenario_id=sid,training_seed=seed,value=3.,
             fixed_geometry={'status':'VERIFIED'},original_duration_s=1200,analysis_kind='prefix_of_original_1200s')
    return r


def test_missing_case_and_duplicate_case():
    r=case('A')
    assert 'MISSING_CASE' in validate_manifest([r],[r['case_id'],'not_present'])
    assert 'DUPLICATE_CASE_ID' in validate_manifest([r,r],None)


def test_duplicate_trajectory_under_different_names():
    a,b=case('A'),case('B');a['trajectory_content_hash']=b['trajectory_content_hash']='same'
    assert 'DUPLICATE_TRAJECTORY_CONTENT' in validate_manifest([a,b],None)


def test_wrong_version_rejected():
    assert validate_manifest([],[],base='V4R')==['WRONG_BASE_VERSION']


def test_termination_before300_has_no_state_or_metric():
    w=window(steps(297),297)
    assert w['end']['state'] is None and w['range_increment_km'] is None
    assert w['sampled_heat_load_MJ_m2'] is None and w['window_status']=='STOPPED_EARLY'


def test_later_failure_keeps_complete300():
    w=window(steps(),600)
    assert w['range_increment_km']==pytest.approx(.6)
    assert w['end']['state'][-1]==600 and w['sampled_heat_load_MJ_m2']==pytest.approx(.03)
    assert w['dense_audit_status']=='UNVERIFIED'


def test_exact300_end_range_only_not297_state():
    w=window(steps(300),300)
    assert w['end']['range_km']==.6 and w['end']['state'] is None


def test_segment_heat_not_double_counted():
    st=steps();a=window(st,600,0,90);b=window(st,600,90,300);c=window(st,600)
    assert a['range_increment_km']+b['range_increment_km']==pytest.approx(c['range_increment_km'])
    assert a['sampled_heat_load_MJ_m2']+b['sampled_heat_load_MJ_m2']==pytest.approx(c['sampled_heat_load_MJ_m2'])


def test_missing_heat_slot_is_not_zero():
    st=steps();st[20].pop('quantities_start')
    assert window(st,600)['sampled_heat_load_MJ_m2'] is None


def test_fixed_geometry_positive_and_incomplete():
    assert fixed_geometry(steps(9))['status']=='VERIFIED'
    st=steps(9);st[-1]['post_context']={'alpha_prev':.05}
    assert fixed_geometry(st)['status']=='UNVERIFIED'


@pytest.mark.parametrize('field,value',[('target',1),('source',1),('rate',.125)])
def test_constant_cl_is_not_fixed_geometry(field,value):
    st=steps(9)
    for s in st:s['CL_cmd']=.025
    st[1]['pre_context'][field]=value
    assert fixed_geometry(st)['status']=='REFUTED'


def test_transition_start_refutes_fixed_even_same_ids():
    st=steps(3);st[0]['transition_started']=True
    assert fixed_geometry(st)['status']=='REFUTED'


def test_missing_group_never_invented():
    result=compare_groups([case('C')],['C_s1'])
    assert all(v['status']=='BLOCKED' for v in result.values())


def test_different_policy_weights_allowed():
    rows=[case(g) for g in 'ABCDE'];rows[3]['policy_hash']='other'
    result=compare_groups(rows,[r['case_id'] for r in rows])
    assert all(v['status']=='DESCRIPTIVE_COMPARABLE' for v in result.values())


@pytest.mark.parametrize('field',COMMON)
def test_common_conditions_cannot_be_silently_mixed(field):
    rows=[case(g) for g in 'ABCDE'];rows[3][field]='CHANGED'
    assert compare_groups(rows,[r['case_id'] for r in rows])['D-C']['status']=='BLOCKED'


def test_fixed_group_requires_full_identity():
    rows=[case(g) for g in 'ABCDE'];rows[4]['fixed_geometry']['status']='UNVERIFIED'
    assert 'FIXED_IDENTITY_NOT_VERIFIED' in compare_groups(rows,[r['case_id'] for r in rows])['D-E']['issues']


def test_missing_metric_failure_is_not_imputed():
    rows=[case(g) for g in 'ABCDE'];rows[3]['value']=None
    r=compare_groups(rows,[r['case_id'] for r in rows])['D-C']
    assert r['statistics'] is None and 'MISSING_METRIC_NO_IMPUTATION' in r['issues']


def test_legacy_success_without_flag_is_not_contradiction_or_verified():
    d={'stop':'SUCCESS','t_end_s':1200}
    v=validation_summary(d)
    assert v['stop']=='DONE' and 'completed' not in v and d['stop']=='SUCCESS'
    assert prefix(steps(1200),v)['completion_category']=='UNVERIFIED_DONE'


def test_real_completion_contradiction_still_fails():
    with pytest.raises(ValueError,match='CONTRADICTORY'):
        validation_summary({'stop':'SUCCESS','t_end_s':297})
    with pytest.raises(ValueError,match='CONTRADICTORY'):
        prefix(steps(300),{'stop':'SUCCESS','t_end_s':300,'completed':True})


def test_data_conversion_does_not_execute_production():
    code = ("import sys; import evidence; "
            "assert not any(k.startswith(('target_rl', 'certified_flight', "
            "'rollout_improvement')) for k in sys.modules)")
    result = subprocess.run([sys.executable, "-c", code],
                            cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_outside_write_rejected(tmp_path):
    with pytest.raises(ValueError,match='OUTPUT_OUTSIDE'):
        write(tmp_path,'bad.txt','x')
