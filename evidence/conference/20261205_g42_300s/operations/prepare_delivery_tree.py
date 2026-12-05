"""Prepare a reviewable result directory from the fully verified archive.

Run only after reading the terminal experiment report. No git publication here.
The full archive retains all records; readable copies are navigation conveniences.
"""
import argparse,fnmatch,gzip,hashlib,importlib.util,io,json,os,shutil,tarfile
from pathlib import Path
HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('export',str(HERE/'download_evidence.py'))
export=importlib.util.module_from_spec(spec);spec.loader.exec_module(export)
PATTERNS=[
 'results/*.json','results/report/*','results/stages/*/*','results/frozen/*',
 'results/surrogate/*.json','results/surrogate/controller.npz','results/surrogate/qualification/*',
 'results/train/*/state.json','results/train/*/identity.json','results/train/*/TRAIN_COMPLETE.json',
 'results/train/*/checkpoints/*','results/train/*/iter_*/labels.json','results/train/*/error_*.json',
 'results/smoke/*/summary.json','results/smoke/*/COMPLETE.json','results/smoke/*/identity.json',
 'results/evaluation/*/*/summary.json','results/evaluation/*/*/COMPLETE.json',
 'results/evaluation/*/*/error.json','cloud_operations/*','source_manifest.json']

def selected(name):
    # fnmatch's * also spans '/', so explicitly avoid copying all nested JSON
    # files via the root-level and surrogate-level patterns.
    if name.startswith('results/') and name.count('/')==1 and name.endswith('.json'):return True
    if name.startswith('results/surrogate/') and name.count('/')==2 and name.endswith('.json'):return True
    return any(fnmatch.fnmatchcase(name,p) for p in PATTERNS if p not in ('results/*.json','results/surrogate/*.json'))

def main():
    p=argparse.ArgumentParser();p.add_argument('download',type=Path);p.add_argument('destination',type=Path)
    p.add_argument('--release-assets',action='store_true',help='Keep full binary chunks in a release; put manifest and links in the branch')
    a=p.parse_args()
    receipt=json.loads((a.download/'VERIFIED.json').read_text())
    download=json.loads((a.download/'DOWNLOAD.json').read_text())
    manifest=json.loads((a.download/'EXPORT_MANIFEST.json').read_text())
    if receipt['status']!='VERIFIED' or not receipt['authorized_credential_checked']:raise ValueError('Full verification/credential scan required')
    if receipt['source_commit']!='389bce66802d498a0ab8c3f707d81ed4801c94af':raise ValueError('Different experiment')
    # The already compressed evidence also becomes Git objects on publication.
    # Reserve that space and avoid duplicating the large archive on one volume.
    existing=a.destination.parent
    while not existing.exists():existing=existing.parent
    same_volume=a.download.stat().st_dev==existing.stat().st_dev
    required=(0 if a.release_assets else (1 if same_volume else 2))*download['bytes']+2*1024**3
    if shutil.disk_usage(existing).free < required:
        raise ValueError('Insufficient free space for Git objects plus 2 GiB headroom; choose a larger volume')
    a.destination.mkdir(parents=True,exist_ok=False)
    full=a.destination/'complete_evidence';full.mkdir()
    paths=[]
    for item in download['chunks']:
        source=a.download/item['name']
        if source.stat().st_size!=item['bytes'] or export.sha(source)!=item['sha256']:raise ValueError('Archive chunk changed')
        if a.release_assets:
            pass
        elif source.stat().st_dev==full.stat().st_dev:
            os.link(str(source),str(full/item['name']))
        else:
            shutil.copyfile(str(source),str(full/item['name']))
        paths.append(source)
    for name in ('DOWNLOAD.json','VERIFIED.json'):shutil.copyfile(str(a.download/name),str(full/name))
    with (a.download/'EXPORT_MANIFEST.json').open('rb') as source,(full/'EXPORT_MANIFEST.json.gz').open('xb') as target:
        with gzip.GzipFile(filename='',mode='wb',fileobj=target,mtime=0,compresslevel=6) as zipped:shutil.copyfileobj(source,zipped)
    indexed={x['path']:x for x in manifest['files']};readable=[];large=[]
    with io.BufferedReader(export.ChunkReader(paths)) as joined:
        with tarfile.open(fileobj=joined,mode='r|gz') as tar:
            for member in tar:
                if member.name not in indexed or not selected(member.name):continue
                if member.size>90*1024*1024:
                    large.append(member.name);continue
                if not member.isfile() or '..' in Path(member.name).parts or member.name.startswith('/'):
                    raise ValueError('Unsafe member')
                dst=a.destination/'readable'/member.name;dst.parent.mkdir(parents=True,exist_ok=True)
                h=hashlib.sha256()
                with tar.extractfile(member) as source,dst.open('xb') as target:
                    for data in iter(lambda:source.read(1024*1024),b''):target.write(data);h.update(data)
                if h.hexdigest()!=indexed[member.name]['sha256']:raise ValueError('Readable copy differs')
                readable.append(member.name)
    summary={'source_commit':receipt['source_commit'],'pipeline_status':receipt['pipeline_status'],
        'all_original_output_files_in_archive':manifest['files_count'],
        'uncompressed_bytes':manifest['total_uncompressed_bytes'],'compressed_bytes':download['bytes'],
        'readable_files':len(readable),'large_readable_files_available_in_full_archive':large,
        'full_archive_originals_deleted':False,'complete_archive_sha256':download['archive_sha256'],
        'binary_storage':'GitHub release assets' if a.release_assets else 'branch files'}
    if a.release_assets:
        release='https://github.com/769222452/dqn-final/releases/tag/conference-300s-g42-evidence-20261205'
        (full/'README.md').write_text('# Complete raw evidence\n\nDownload all chunks from '+release+' .\n\n'
            'The chunks concatenate in DOWNLOAD.json order into one tar.gz. Verify each SHA256 and the combined SHA256 before extracting. '
            'All original cloud output files are included, with no data deletion. This directory stores the verification manifests; large binary chunks are release assets.\n',encoding='utf-8')
    (a.destination/'DELIVERY.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (a.destination/'READABLE_INDEX.json').write_text(json.dumps(readable,indent=2),encoding='utf-8')
    print(json.dumps(summary))

if __name__=='__main__':main()
