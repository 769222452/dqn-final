"""Assemble a separate evidence root for the cloud comparison. Never touch original training files."""
import os,sys,tarfile,re,hashlib,shutil,json
from pathlib import Path
from .verify_pairs import require,digest,read

TRAIN=Path(os.environ['ARS17_ROOT']).resolve()
CLOUD=TRAIN.parent/'ars17_cloud_96'
RESULT=CLOUD/'output'
def put(f,b):
    f.parent.mkdir(parents=True,exist_ok=True)
    if not f.exists():
        with f.open('xb')as stream:stream.write(b)
    require(f.read_bytes()==b,'different file '+str(f))
def restore(source,f):
    require(source.is_file() and not source.is_symlink(),'not file')
    if not f.exists():
        f.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,f)
    require(hashlib.sha256(f.read_bytes()).digest()==hashlib.sha256(source.read_bytes()).digest(),'evidence changed')
def stage():
    for name in ['protocol.json','search_design.json','eval_design.json','cohorts.json','frozen.json','policies/final.json']:
        restore(TRAIN/name,RESULT/name)
    restore(TRAIN.parent/'gen15/verified/morph/policy_v15.json',RESULT/'policies/v15.json')
    for folder in ('flights','policies'):
        for f in (TRAIN/folder).rglob('*'):
            if f.is_file():
                require(f.suffix in ('.gz','.json'),'unknown data')
                restore(f,RESULT/'training'/f.relative_to(TRAIN))
    for name in ['protocol.json','search_design.json','eval_design.json','cohorts.json','fit_baseline.json','batches.json',
                 'frozen.json','unit.txt','round01.json','round02.json','round03.json','round04.json']:
        restore(TRAIN/name,RESULT/'training'/name)
    for k in ('base','train','design','eval_design','recheck'):
        for ext in ('.log','.err'):
            f=TRAIN/(k+ext)
            if ext=='.err':require(f.stat().st_size==0,'check errors '+k)
            restore(f,RESULT/'training'/f.name)
    print('STAGED',len(list((RESULT/'training/flights').glob('*/*.gz'))))
def extract(job,checksum):
    require(job.isdigit() and re.fullmatch('[0-9a-f]{64}',checksum),'job or SHA')
    tar=CLOUD/('result_'+job+'.tar')
    require(hashlib.sha256(tar.read_bytes()).hexdigest()==checksum,'downloaded archive invalid')
    found=set()
    with tarfile.open(tar,mode='r:')as tf:
        for m in tf:
            if m.isdir():continue
            p=m.name
            require(m.isreg() and p not in found and m.size<12*1024**2 and re.fullmatch(
                r'(flights/(v15|final|reload)/[0-9]+\.json\.gz|platform\.json|(fit|hold|dev)_receipt\.json|done\.json|'
                r'cloud/(job\.id|slurm-[0-9]+\.(out|err)|accounting\.txt|time|end|exit|preflight\.json|launch\.sha256|checkpoint\.sha256|DRIVER_COMMIT))',p),'unexpected archive member '+p)
            found.add(p)
            put(RESULT/p,tf.extractfile(m).read())
    require(len([p for p in found if p.startswith('flights/')])==563,'incomplete flights')
    require(read(RESULT/'platform.json')['slurm']==job and (RESULT/'cloud/exit').read_text().strip()=='0','wrong job')
    require(digest(read(RESULT/'cloud/preflight.json'))==digest(read(RESULT/'platform.json')['runtime']),'runtime drift')
    require((RESULT/'cloud'/f'slurm-{job}.err').stat().st_size==0,'inspect scheduler stderr')
    put(RESULT/'cloud/archive.sha256',(checksum+'  '+tar.name+'\n').encode())
    print('RECEIVED',job,len(found),checksum)
if __name__=='__main__':
    if sys.argv[1]=='stage':stage()
    else:extract(*sys.argv[1:])
