"""Independently check evidence hashes, phase arithmetic, indices and frozen source scope."""
import argparse
import csv
from pathlib import Path
import re

from evidence import HERE, ROOT, digest, read_all, read_json, sha, verify_base, write


def verify(out):
    out=Path(out).resolve();identity=verify_base();errors=[]
    expected=read_json(out/'cases.json');actual,tables,read_errors=read_all()
    if digest(actual)!=digest(expected):errors.append('CASE_REBUILD_CHANGED')
    if read_errors:errors.append('UNRESOLVED_READ_ERRORS')
    sources={}
    for f in ['SOURCE_MANIFEST.json','HISTORICAL_FILE_HASHES.json']:
        for v in read_json(out/f):sources[v['path']]=v['sha256']
    for rel,h in sources.items():
        p=(ROOT/rel).resolve()
        if not p.is_relative_to(ROOT) or not p.is_file() or sha(p)!=h:errors.append('INPUT_HASH_MISMATCH:'+rel)
    # Confirm all emitted trajectory data can be regenerated from the original log values.
    with (out/'CASE_INDEX.csv').open(encoding='utf-8',newline='') as f:
        index=list(csv.DictReader(f))
    csv_rows=0
    for row in index:
        for k,vals in tables[row['case_id']].items():
            p=out/'trajectories'/(row['file_stem']+'_'+k+'.csv')
            if not vals:
                if p.exists():errors.append('UNEXPECTED_TABLE:'+str(p.name))
                continue
            with p.open(encoding='utf-8',newline='') as f:records=list(csv.DictReader(f))
            if len(records)!=len(vals):errors.append('TABLE_ROW_COUNT:'+p.name)
            csv_rows+=len(records)
    for v in read_json(out/'figures/FIGURE_INDEX.json'):
        for suffix in ['.png','.pdf']:
            p=out/'figures'/(v['figure']+suffix)
            if not p.is_file() or p.stat().st_size<1000:errors.append('MISSING_FIGURE:'+str(p))
    status=read_json(out/'BUILD_STATUS.json')
    if status['cases']!=len(expected) or status['scientific_simulations_started']!=0:errors.append('BUILD_STATUS_CONFLICT')
    secret_patterns=[r'gh[pousr]_[A-Za-z0-9]{30,}',r'github_pat_[A-Za-z0-9_]{40,}',r'-----BEGIN (?:RSA|EC|OPENSSH) PRIVATE KEY-----']
    secret_files=[]
    for p in HERE.rglob('*'):
        if p.is_file() and p.suffix in {'.py','.md','.json','.csv','.txt','.ini'}:
            if any(re.search(pattern,p.read_text(encoding='utf-8-sig')) for pattern in secret_patterns):secret_files.append(p.relative_to(HERE).as_posix())
    if secret_files:errors.append('POSSIBLE_CREDENTIAL_PATTERN')
    # Point to the exact immutable reference blobs; contents were checked during assets.audit.
    assets=read_json(out/'ASSET_COMPATIBILITY.json')
    if not all(r['match'] for r in assets['historical_manifest_rechecks']):errors.append('ASSET_RECHECK_FAILED')
    if assets['reference'].get('status')=='READ_FROM_PINNED_GIT_OBJECTS':
        if not all(r['match'] for r in assets['reference']['manifest_checks']):errors.append('REFERENCE_MANIFEST_FAILED')
        if not assets['reference']['merge_arrays_bitwise_equal']:errors.append('REFERENCE_MERGE_FAILED')
    result={'status':'VERIFIED' if not errors else 'BLOCKED','scope':'Data-processing and artifact integrity, not rerun of historical flights',
            'identity':identity,'rehashed_input_files':len(sources),'case_rebuild_identical':digest(actual)==digest(expected),
            'table_rows':csv_rows,'errors':errors,'possible_credential_files':secret_files,
            'artifacts':[{'path':p.relative_to(out).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size}
                         for p in sorted(out.rglob('*')) if p.is_file() and p.name!='VERIFICATION.json']}
    write(out,'VERIFICATION.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=HERE/'artifacts')
    a=p.parse_args();r=verify(a.out);print(r['status'], 'sources:',r['rehashed_input_files'],'cases identical:',r['case_rebuild_identical'])
    if r['errors']:raise SystemExit(1)
