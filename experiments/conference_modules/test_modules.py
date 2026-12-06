import csv
import json
from copy import deepcopy
from pathlib import Path
import pytest
from experiments.conference_modules import run as R

def test_only_primary_controller_changes():
    configs=R.paired_configs(R.INPUTS/'surrogate/controller.npz')
    a=deepcopy(configs['ablated']);a['physical']['primary_controller']='surrogate'
    assert a==configs['full']
    assert len(a['physical']['allowed_geometry_ids'])==2089
    assert a['physical']['start_geometry']=='ladder_00000'
    assert a['physical']['transition']['duration_s']==8
    assert a['safety_options']['lookahead_enabled']
    assert a['safety_options']['lookahead_horizon_s']==30

def test_every_policy_is_original_frozen_copy():
    manifest=R.load(R.INPUTS/'FROZEN.json')
    assert len(manifest['policies'])==14
    for item in manifest['policies']:
        assert R.sha256(R.INPUTS/item['path'])==item['sha256']

def test_seven_seeds_not_five_ensemble_members():
    assert list(R.SEEDS)==[17,23,41,59,83,97,101]
    for seed in R.SEEDS:
        b=R.load(R.INPUTS/f'frozen/morph_s{seed}.json')
        assert b['seed']==seed and b['features']['ensemble_members']==5

def test_existing_matrix_complete_fixed_identity():
    p=R.ROOT/'evidence/conference/20261206_g42_classical/comparison_inputs/report/cases.csv'
    assert R.sha256(p)=='815dae22f3f2269b4d8603510ab04ebc102807ba1f17df64825b4210cc81466a'
    rows=list(csv.DictReader(p.open(encoding='utf-8-sig')))
    assert len(rows)==len({(r['method_id'],r['scenario_id']) for r in rows})==656
    fixed=[r for r in rows if r['mode']=='fixed']
    assert all(r['fixed_geometry_verified']=='True' and int(r['geometry_changes'])==0 for r in fixed)

def test_feedback_failures_not_dropped():
    ev=R.load(R.ROOT/'evidence/conference/20261206_g42_noplan/results/EVALUATION.json')
    rows=ev['cases'];test=[r for r in rows if r['scenario']['split']=='test']
    assert len(rows)==41 and len(test)==40
    assert sum(r['completed'] for r in test)==29
    assert all(r['t_end_s']<300 for r in test if not r['completed'])

def test_comparison_input_manifest():
    for rel,digest in R.load(R.INPUTS/'MANIFEST.json').items():
        assert R.sha256(R.INPUTS/rel)==digest
