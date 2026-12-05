"""Download a terminal run, retaining every output and verifying every SHA256.

No cloud files are created, replaced or removed. Binary chunks never print.
An unsuccessful download remains in its own directory for inspection.
"""
import argparse, gzip, hashlib, importlib.util, io, json, os, re, tarfile, threading
from pathlib import Path

CHUNK_BYTES=64*1024*1024
HERE=Path(__file__).parent

class ChunkReader(io.RawIOBase):
    def __init__(self, paths):
        super().__init__();self.paths=iter(paths);self.current=None
    def readable(self):return True
    def readinto(self, buffer):
        while True:
            if self.current is None:
                path=next(self.paths,None)
                if path is None:return 0
                self.current=Path(path).open('rb')
            n=self.current.readinto(buffer)
            if n:return n
            self.current.close();self.current=None
    def close(self):
        if self.current:self.current.close()
        super().close()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()

def scan_credentials(data, password):
    if password and password in data:raise ValueError('Authorized credential found in exported file')
    if re.search(br'-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{50,}',data):
        raise ValueError('Credential-like content found in exported file')

def verify(folder):
    folder=Path(folder);download=json.loads((folder/'DOWNLOAD.json').read_text())
    paths=[];combined=hashlib.sha256()
    for item in download['chunks']:
        path=folder/item['name']
        if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:raise ValueError('Chunk differs: '+item['name'])
        paths.append(path)
        with path.open('rb') as f:
            for data in iter(lambda:f.read(1024*1024),b''):combined.update(data)
    if combined.hexdigest()!=download['archive_sha256']:raise ValueError('Combined archive hash differs')
    password=os.environ.get('BSCC_SSH_PASSWORD','').encode()
    observed={};manifest=None
    with io.BufferedReader(ChunkReader(paths)) as joined:
        with tarfile.open(fileobj=joined,mode='r|gz') as tar:
            for member in tar:
                if not member.isfile() or member.name.startswith('/') or '..' in Path(member.name).parts:
                    raise ValueError('Unsafe archive entry')
                if member.name in observed:raise ValueError('Duplicate archive entry')
                h=hashlib.sha256();count=0;carry=b'';parts=[]
                with tar.extractfile(member) as source:
                    for data in iter(lambda:source.read(1024*1024),b''):
                        h.update(data);count+=len(data);scan_credentials(carry+data,password);carry=data[-512:]
                        if member.name=='EXPORT_MANIFEST.json':parts.append(data)
                if member.name=='EXPORT_MANIFEST.json':
                    if manifest is not None:raise ValueError('Duplicate export manifest')
                    manifest=json.loads(b''.join(parts).decode())
                else:observed[member.name]={'bytes':count,'sha256':h.hexdigest()}
    if manifest is None:raise ValueError('Export incomplete: missing manifest')
    expected={x['path']:{'bytes':x['bytes'],'sha256':x['sha256']} for x in manifest['files']}
    if expected!=observed or len(expected)!=manifest['files_count']:raise ValueError('Per-file manifest mismatch')
    if sum(x['bytes'] for x in observed.values())!=manifest['total_uncompressed_bytes']:raise ValueError('Total size differs')
    (folder/'EXPORT_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    receipt={'status':'VERIFIED','source_commit':manifest['source_commit'],'pipeline_status':manifest['pipeline_status'],
             'files_verified':len(observed),'archive_sha256':download['archive_sha256'],'credential_scan_passed':True,
             'authorized_credential_checked':bool(password),'originals_deleted':False}
    (folder/'VERIFIED.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt))

def download(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    spec=importlib.util.spec_from_file_location('bscc','C:/Users/LENOVO/.codex/v4r-cloud-20261203/bscc.py')
    b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
    c=b.paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(b.PinnedKey())
    chunks=[];total=0;digest=hashlib.sha256();stream=None;current_hash=None;current_size=0;stderr=[]
    try:
        c.connect(b.HOST,port=22,username='t6s012851@BSCC-T6',password=os.environ['BSCC_SSH_PASSWORD'],
                  timeout=20,auth_timeout=30,banner_timeout=20,look_for_keys=False,allow_agent=False)
        c.get_transport().set_keepalive(15)
        script=(HERE/'remote_terminal_pack.py').read_text(encoding='utf-8')
        _,out,err=c.exec_command("/usr/bin/python3 -B - <<'G42_EXPORT_SCRIPT'\n"+script+"\nG42_EXPORT_SCRIPT\n",timeout=60)
        out.channel.settimeout(None)
        def read_progress():
            for line in err:
                stderr.append(line)
                print('EXPORT '+line.strip(),flush=True)
        thread=threading.Thread(target=read_progress,daemon=True);thread.start()
        while True:
            data=out.read(min(1024*1024,CHUNK_BYTES-current_size))
            if not data:break
            if stream is None:
                name='full_evidence.tar.gz.part%04d'%(len(chunks)+1);stream=(folder/name).open('xb');current_hash=hashlib.sha256()
            stream.write(data);current_hash.update(data);digest.update(data);current_size+=len(data);total+=len(data)
            if current_size==CHUNK_BYTES:
                stream.close();stream=None;chunks.append({'name':name,'bytes':current_size,'sha256':current_hash.hexdigest()});current_size=0
                print('Downloaded %d MiB'%(total//1048576),flush=True)
        if stream:
            stream.close();stream=None;chunks.append({'name':name,'bytes':current_size,'sha256':current_hash.hexdigest()})
        code=out.channel.recv_exit_status();thread.join(timeout=10)
        if code:raise RuntimeError('Remote export failed: '+''.join(stderr))
        result={'status':'DOWNLOADED_NOT_YET_VERIFIED','archive_sha256':digest.hexdigest(),'bytes':total,'chunks':chunks,'stderr':stderr}
        (folder/'DOWNLOAD.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    except BaseException as exc:
        (folder/'DOWNLOAD_ERROR.txt').write_text(repr(exc),encoding='utf-8');raise
    finally:
        if stream:stream.close()
        c.close()
    verify(folder)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['download','verify']);p.add_argument('destination',type=Path);a=p.parse_args()
    (download if a.mode=='download' else verify)(a.destination)
