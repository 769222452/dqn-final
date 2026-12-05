"""Stream a terminal G42 run as a deterministic, fully hashed tar.gz. No writes."""
import gzip, hashlib, io, json, os, stat, subprocess, sys, tarfile
from pathlib import Path

BASE = Path('/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203')
OPS = BASE/'deployment/conference_300s_g42_20261205'
PKG = BASE/'incoming/conference_300s_g42_20261205'
OUT = PKG/'source/runs/conference_300s_g42_20261205'
COMMIT = '389bce66802d498a0ab8c3f707d81ed4801c94af'

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()

def terminal_check():
    job=(OPS/'jobid.txt').read_text().strip()
    if job!='39315331':raise ValueError('Different job identity')
    queue_result=subprocess.run(['squeue','-h','-j',job,'-o','%T'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
    queue=queue_result.stdout.decode().strip()
    if queue:raise ValueError('Allocation still listed: '+queue)
    if queue_result.returncode and b'Invalid job id specified' not in queue_result.stderr:
        raise ValueError('Queue query unavailable: '+queue_result.stderr.decode())
    accounting=subprocess.check_output(['sacct','-X','-j',job,'--format=JobIDRaw,State,ExitCode,Elapsed,AllocCPUS,End','-Pn'],timeout=30).decode()
    row=next((x.split('|') for x in accounting.splitlines() if x.split('|')[0]==job),None)
    if not row or row[1].split()[0] not in ('COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'):
        raise ValueError('No terminal scheduler record')
    exit_code=int((OPS/'run'/('exit-'+job+'.txt')).read_text().strip())
    pipeline=json.loads((OUT/'PIPELINE.json').read_text())
    if pipeline['status'] not in ('COMPLETE','FAILED','INTERRUPTED'):
        raise ValueError('Pipeline not terminal')
    if (pipeline['status']=='COMPLETE') != (exit_code==0):
        raise ValueError('Exit code/pipeline status disagree; inspect first')
    if pipeline['status']=='COMPLETE' and (row[1]!='COMPLETED' or row[2]!='0:0'):
        raise ValueError('Scheduler does not confirm successful completion')
    manifest=json.loads((PKG/'source_manifest.json').read_text())
    if manifest['source_commit']!=COMMIT:raise ValueError('Different source commit')
    for relative,expected in manifest['files_sha256'].items():
        if digest(PKG/'source'/relative)!=expected:raise ValueError('Frozen source changed: '+relative)
    return {'job':job,'exit_code':exit_code,'pipeline_status':pipeline['status'],'source_commit':COMMIT,
            'source_files_verified':len(manifest['files_sha256']),'scheduler_accounting':accounting}

class HashReader:
    def __init__(self, stream):self.stream=stream;self.h=hashlib.sha256();self.n=0
    def read(self,n=-1):
        data=self.stream.read(n);self.h.update(data);self.n+=len(data);return data

def main():
    identity=terminal_check()
    print('Terminal and frozen source verified',file=sys.stderr,flush=True)
    entries=[]
    for root,prefix in ((OUT,'results'),(OPS,'cloud_operations')):
        for folder,dirs,files in os.walk(str(root),followlinks=False):
            for name in dirs:
                if (Path(folder)/name).is_symlink():raise ValueError('Unexpected directory symlink')
            for name in files:
                p=Path(folder)/name
                if p.is_symlink() or not p.is_file():raise ValueError('Unexpected nonregular file')
                entries.append((prefix+'/'+p.relative_to(root).as_posix(),p))
    entries.append(('source_manifest.json',PKG/'source_manifest.json'))
    entries.sort()
    print('Inventory files='+str(len(entries)),file=sys.stderr,flush=True)
    hashes=[]
    with gzip.GzipFile(filename='',mode='wb',fileobj=sys.stdout.buffer,compresslevel=3,mtime=0) as zipped:
        with tarfile.open(fileobj=zipped,mode='w|',format=tarfile.PAX_FORMAT) as tar:
            for name,p in entries:
                before=p.stat()
                info=tarfile.TarInfo(name);info.size=before.st_size;info.mode=0o444;info.mtime=int(before.st_mtime)
                with p.open('rb') as stream:
                    reader=HashReader(stream);tar.addfile(info,reader)
                after=p.stat()
                if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns) or reader.n!=before.st_size:
                    raise RuntimeError('File changed during export: '+name)
                hashes.append({'path':name,'bytes':reader.n,'sha256':reader.h.hexdigest()})
                if len(hashes)%25000==0:print('Packed files='+str(len(hashes)),file=sys.stderr,flush=True)
            identity.update(files=hashes,files_count=len(hashes),total_uncompressed_bytes=sum(x['bytes'] for x in hashes),
                            excluded_files=[],originals_deleted=False)
            data=(json.dumps(identity,sort_keys=True,indent=2)+'\n').encode()
            info=tarfile.TarInfo('EXPORT_MANIFEST.json');info.size=len(data);info.mode=0o444;info.mtime=0
            tar.addfile(info,io.BytesIO(data))

if __name__=='__main__':main()
