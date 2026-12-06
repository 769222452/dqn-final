"""Archive all new raw logs with per-file hashes; preserve the original run folders."""
import hashlib
from pathlib import Path
import re
import shutil
import zipfile
from experiments.conference_modules.run import OUT, EVIDENCE, load, sha256, write_json

def main():
    assert load(OUT/'COMPLETE.json')['expected']==14
    assert load(OUT/'VERIFIED.json')['new_flights']==14
    assert not list(OUT.rglob('error.json'))
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    records={p.relative_to(OUT).as_posix():{'sha256':sha256(p),'bytes':p.stat().st_size} for p in files}
    patterns=[rb'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',rb'gh[pousr]_[A-Za-z0-9]{30,}',
              rb'github_pat_[A-Za-z0-9_]{30,}',rb'https?://[^\s/:]+:[^\s/@]+@']
    for p in files+list((EVIDENCE/'inputs').rglob('*')):
        if p.is_file() and p.suffix in ['.json','.jsonl','.txt','.py','.md']:
            b=p.read_bytes()
            if any(re.search(pattern,b) for pattern in patterns): raise ValueError('Credential-like content in '+str(p))
    dest=EVIDENCE/'raw_flights.zip'
    if not dest.exists():
        temporary=dest.with_suffix('.zip.tmp')
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for p in files:z.write(p,p.relative_to(OUT).as_posix())
        temporary.replace(dest)
    with zipfile.ZipFile(dest) as z:
        assert set(z.namelist())==set(records)
        for rel,r in records.items():
            assert hashlib.sha256(z.read(rel)).hexdigest()==r['sha256'],rel
    summaries=EVIDENCE/'summaries'
    for p in files:
        if p.name in ['summary.json','identity.json','COMPLETE.json','VERIFIED.json','RUN_IDENTITY.json','SMOKE.json']:
            target=summaries/p.relative_to(OUT);target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert sha256(target)==sha256(p)
            else:shutil.copyfile(p,target)
    manifest={'archive_sha256':sha256(dest),'archive_bytes':dest.stat().st_size,
        'files':records,'all_entries_sha256_verified':True,'credential_pattern_scan':'PASS',
        'raw_run_folders_preserved':True,'source_execution_commit':load(OUT/'RUN_IDENTITY.json')['source_commit']}
    write_json(EVIDENCE/'RAW_MANIFEST.json',manifest)
    print({'file_count':len(files),'zip_bytes':dest.stat().st_size,'sha256':manifest['archive_sha256']})

if __name__=='__main__':main()
