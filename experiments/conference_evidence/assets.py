"""Audit the historical assets and a read-only, pinned reference Git object store."""
import hashlib
import io
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import loadmat

from evidence import BASE, HERE, ROOT, REFERENCE, digest, evidence, git, read_json, sha, verify_base


class Reference:
    def __init__(self, repo):
        self.repo = Path(repo).resolve()
        self.records = {}
        self.files = self.call('ls-tree','-r','--name-only',REFERENCE).decode().splitlines()
        actual=self.call('rev-parse',REFERENCE+'^{commit}').decode().strip()
        if actual!=REFERENCE:raise ValueError('WRONG_REFERENCE_COMMIT')

    def call(self,*args):
        return subprocess.check_output(['git','-c','safe.directory='+self.repo.as_posix(),
                                        '-C',str(self.repo),*args],stderr=subprocess.PIPE,
                                       env=dict(os.environ,GIT_NO_LAZY_FETCH='1'))

    def read(self,path):
        data=self.call('show',REFERENCE+':'+path)
        self.records[path]={'path':path,'commit':REFERENCE,'sha256':hashlib.sha256(data).hexdigest(),
                            'git_blob':hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest(),
                            'bytes':len(data)}
        return data

    def json(self,path):
        from common import loads
        return loads(self.read(path).decode('utf-8-sig'))

    def npz(self,path):
        with np.load(io.BytesIO(self.read(path)),allow_pickle=False) as f:
            return {k:f[k] for k in f.files}


def leading_edges():
    base=ROOT/'data/geometry_subset/geometries'
    ref=loadmat(base/'G42/native_geometry.mat')
    names=['wav_'+v for v in ('x','y','z')]+['wav_up_'+v for v in ('x','y','z')]
    rows=[]
    for p in sorted(base.glob('*/native_geometry.mat')):
        m=loadmat(p)
        match=all(m[k].shape==ref[k].shape for k in names)
        max_error=max(float(np.max(np.abs(m[k][:,0]-ref[k][:,0]))) for k in names) if match else None
        rows.append({'geometry_id':p.parent.name,'coordinate_column':'[:,0]',
                     'same_shape_as_G42':match,'max_abs_LE_component_difference_m':max_error,
                     'exact_equal_to_G42':match and all(np.array_equal(m[k][:,0],ref[k][:,0]) for k in names),
                     'evidence':evidence(p)})
    return {'definition':'Ordered first-column XYZ, upper and lower; no alignment, scaling or interpolation.',
            'scope':'Discrete geometry evidence, not mechanical transition feasibility.', 'rows':rows,
            'exact_equal_count':sum(r['exact_equal_to_G42'] for r in rows),
            'within_1e_9_m_count':sum(r['max_abs_LE_component_difference_m'] is not None and r['max_abs_LE_component_difference_m']<=1e-9 for r in rows),
            'max_component_difference_m':max(r['max_abs_LE_component_difference_m'] for r in rows if r['max_abs_LE_component_difference_m'] is not None)}


def audit(reference_repo=None):
    identity=verify_base()
    prior=read_json(HERE.with_name('conference_evidence_300s')/'reports/SOURCE_AND_ASSET_AUDIT.json')
    checked=[]
    # Rehash the previous audit's evidence instead of assuming the old report remains valid.
    source_paths={x['path']:x['sha256'] for x in prior['source_files']}
    for item in prior['database']['asset_checks']:
        source_paths[prior['database']['path']+'/'+item['path']]=item['expected_sha256']
    for m in prior['surrogate_assets']:
        source_paths[m['metadata']['path']]=m['metadata']['sha256']
        for x in m['links']:source_paths[x['path']]=x['expected_sha256']
    for p,expected in sorted(source_paths.items()):
        actual=sha(ROOT/p)
        checked.append({'path':p,'expected_sha256':expected,'actual_sha256':actual,'match':actual==expected})
    if not all(x['match'] for x in checked):raise ValueError('HISTORICAL_ASSET_CHANGED')
    with np.load(ROOT/'data/geometry_subset/aerodynamics/p2_grid.npz') as f:
        old={k:f[k] for k in f.files}
    le=leading_edges()
    matrix=[{'asset':'historical_298_snapshot_and_five_surrogates','status':'COMPATIBLE',
             'scope':'historical file identity and recorded metadata binding only','evidence':'All '+str(len(checked))+' rehashed bindings match'},
            {'asset':'historical_298_common_G42_LE','status':'INCOMPATIBLE' if le['within_1e_9_m_count']<298 else 'COMPATIBLE',
             'scope':'entire library shares G42 first-column coordinates to 1e-9 m',
             'evidence':f"{le['within_1e_9_m_count']}/298 within diagnostic tolerance; tolerance is not a changed flight criterion"},
            {'asset':'retrained_PI17_reloadable_policy_and_labels','status':'MISSING',
             'evidence':prior['training_archives'],'scope':'state.json contains omitted weights/labels; summary arithmetic can still be verified'},
            {'asset':'independent_300s_task','status':'UNVERIFIED',
             'evidence':prior['duration_couplings'],'scope':'Separate mission contract, feature scaling, surrogate qualification and labels not established'}]
    ref_report={'status':'MISSING','required_commit':REFERENCE}
    if reference_repo:
        ref=Reference(reference_repo)
        joined=ref.npz('data/geometry_f8d2000b/aerodynamics/p2_grid.npz')
        first=ref.npz('data/F8D2000/p2_grid.npz');brake=ref.npz('data/BrakeLadder/p2_grid.npz')
        manifest=ref.json('data/geometry_f8d2000b/manifest.json')
        meta=ref.json('data/F8D2000/metadata.json')
        candidates=ref.json('data/geometry_f8d2000b/generator_candidates.json')
        model=ref.json('data/surrogate_v4c/controller.json')
        ref.read('data/surrogate_v4c/controller.npz')
        runtime=ref.json('configs/runtime_v4c.json')
        for p in ['data/F8D2000/README.md','data/BrakeLadder/README.md',
                  'configs/mission.yaml','configs/trajectory.yaml','src/certified_flight/aero.py',
                  'src/certified_flight/surrogate.py','src/target_rl/chain.py']:
            ref.read(p)
        label_path=model['label_files'][0]
        label_present=label_path in ref.files
        label_read_error=None
        if label_present:
            try:ref.read(label_path)
            except subprocess.CalledProcessError:
                label_read_error='Tracked at reference but blob unavailable in local object store; no lazy fetch or substitute dataset'
        allids=joined['geometry_ids'].astype(str).tolist()
        parts={str(g):(z,i) for z in [first,brake] for i,g in enumerate(z['geometry_ids'])}
        same=all(g in parts and all(np.array_equal(joined[k][j],parts[g][0][k][parts[g][1]])
                                   for k in ['CL','CD_pressure','usable_p2']) for j,g in enumerate(allids))
        axis_match=all(np.array_equal(old[k],joined[k]) for k in ['mach_grid','alpha_deg_grid'])
        leading_paths=[p for p in ref.files if (p.startswith('data/F8D2000/') or p.startswith('data/BrakeLadder/'))
                       and (p.endswith('native_geometry.mat') or p.endswith('certificate.json'))]
        binding=[]
        bind_targets={'model_sha256':'data/surrogate_v4c/controller.npz',
                      'snapshot_sha256':'data/geometry_f8d2000b/manifest.json',
                      'mission_sha256':'configs/mission.yaml','trajectory_sha256':'configs/trajectory.yaml',
                      'dataset_sha256':label_path}
        for k,p in bind_targets.items():
            actual=ref.records.get(p,{}).get('sha256')
            binding.append({'field':k,'path':p,'declared':model.get(k),'actual':actual,
                            'matches':actual is not None and actual==model.get(k)})
        source_checks=[]
        for e in manifest['sources']:
            source_checks.append({'path':e['path'],'match':ref.records[e['path']]['sha256']==e['sha256']})
        for e in manifest['files']:
            p='data/geometry_f8d2000b/'+e['path']
            source_checks.append({'path':p,'match':ref.records[p]['sha256']==e['sha256']})
        ref_report={'status':'READ_FROM_PINNED_GIT_OBJECTS','required_commit':REFERENCE,
                    'count':len(allids),'unique_count':len(set(allids)),'tensor_shape':list(joined['CL'].shape),
                    'fields':sorted(joined),'old_fields':sorted(old),
                    'ids':allids,'old_id_overlap':sorted(set(allids)&set(old['geometry_ids'].astype(str))),
                    'base_2000_count':len(first['geometry_ids']),'additional_count':len(brake['geometry_ids']),
                    'additional_ids':brake['geometry_ids'].astype(str).tolist(),
                    'merge_arrays_bitwise_equal':same,'axes_equal_old':axis_match,
                    'mach_support':[float(joined['mach_grid'][0]),float(joined['mach_grid'][-1])],
                    'alpha_support_deg':[float(joined['alpha_deg_grid'][0]),float(joined['alpha_deg_grid'][-1])],
                    'all_usable':bool(joined['usable_p2'].all()),
                    'all_coefficients_finite':bool(np.isfinite(joined['CL']).all() and np.isfinite(joined['CD_pressure']).all()),
                    'manifest_checks':source_checks,'LE_metadata_claim':meta['fixed_3D_leading_edge'],
                    'geometry_certificate_paths_at_reference':leading_paths,
                    'raw_geometry_status':'MISSING' if not leading_paths else 'UNVERIFIED',
                    'candidate_file_count':len(candidates['geometry_ids']),
                    'candidate_file_sha256':ref.records['data/geometry_f8d2000b/generator_candidates.json']['sha256'],
                    'effective_candidate_scope':'Only file count checked; V4R runtime can override. No reference flight started.',
                    'surrogate_metadata':model,'surrogate_bindings':binding,
                    'label_blob_read_error':label_read_error,
                    'runtime_physical':runtime.get('physical'),'source_records':list(ref.records.values())}
        matrix += [
            {'asset':'2091_table_schema_axes','status':'COMPATIBLE' if axis_match and same else 'INCOMPATIBLE',
             'scope':'CL/CD/usable arrays and numerical axes; no claim of flight compatibility',
             'evidence':'2000+91 ID-based merge checked array-by-array; manifest source hashes checked'},
            {'asset':'2091_fixed_LE_raw_geometry','status':'MISSING' if not leading_paths else 'UNVERIFIED',
             'scope':'Selected reference commit, not every branch of repository',
             'evidence':'README describes fixed LE; numerical coordinate/certificate files required to independently audit all 2091'},
            {'asset':'historical_surrogate_directly_on_2091','status':'INCOMPATIBLE',
             'scope':'Direct frozen-metadata substitution',
             'evidence':'Snapshot identity differs; do not rewrite metadata to load historical 298 model'},
            {'asset':'v4c_surrogate_for_historical_max_range','status':'UNVERIFIED',
             'scope':'Recorded model binding versus historical task and execution qualification',
             'evidence':binding},
            {'asset':'historical_policy_on_2091','status':'UNVERIFIED',
             'evidence':'Same CL action schema does not certify new state distribution and geometry generator; retrained PI weights omitted'},
            {'asset':'2091_physical_mechanism_transition','status':'UNVERIFIED',
             'evidence':'8 s coefficient interpolation is a simulation assumption, not a geometry/actuator feasibility certificate'}]
    else:
        matrix.append({'asset':'2091_reference','status':'MISSING','evidence':'Supply --reference-repo with exact pinned objects'})
    return {'identity':identity,'historical_manifest_rechecks':checked,
            'historical_database':prior['database'],'historical_LE_coordinate_check':le,
            'historical_surrogates':prior['surrogate_assets'],'historical_training':prior['training_archives'],
            'historical_method':prior['algorithm'],'duration_couplings':prior['duration_couplings'],
            'reference':ref_report,'compatibility_matrix':matrix,
            'status_definitions':{'COMPATIBLE':'Only within the stated checked scope','INCOMPATIBLE':'Direct use violates stated identity/condition',
                                  'UNVERIFIED':'Needs evidence/qualification','MISSING':'Required asset absent from the selected snapshot'},
            'asset_imported_into_production':False,'metadata_modified':False}
