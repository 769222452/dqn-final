"""Build the audited Linux job. Upload data and the final frozen checkpoint separately."""
import subprocess, io, tarfile, sys
from .archive import ROOT,SRC,sha,read,scan,git,require
def build(phase):
    dst=ROOT.parent/'ars17_cloud_96'
    dst.mkdir(exist_ok=True)
    items={}
    def add(name,p):
        require(not p.is_symlink() and p.is_file(),'missing file')
        data=p.read_bytes()
        scan(name,data)
        items[name]=data
    if phase=='launch':
        require(not git('status','--porcelain','--','.'),'uncommitted package')
        for name,h in read(ROOT/'protocol.json')['code'].items():
            name=name.replace('\\','/')
            add(name,SRC.parent/name)
            require(sha(items[name])==h,'config/source change')
        for name in ['__init__.py','verify_pairs.py','cloud96.py','search.py','inside96.sh','cloud96.sbatch']:
            add('ars17/'+name,SRC/name)
        for name in ('teacher_source.sha256','source.sha256'):add('inputs/'+name,SRC.parent/'inputs'/name)
        for name in ('protocol.json','search_design.json','cohorts.json','eval_design.json'):add('sealed/'+name,ROOT/name)
        add('sealed/policies/v15.json',ROOT.parent/'gen15/verified/morph/policy_v15.json')
        items['DRIVER_COMMIT']=(git('rev-parse','HEAD')+'\n').encode()
    elif phase=='checkpoint':
        for name in ('frozen.json','policies/final.json'):add('sealed/'+name,ROOT/name)
    else:raise ValueError('phase')
    items[phase+'.sha256']=''.join(sha(v)+'  '+k+'\n' for k,v in sorted(items.items())).encode()
    b=io.BytesIO()
    with tarfile.open(fileobj=b,mode='w')as tf:
        for k,v in sorted(items.items()):
            info=tarfile.TarInfo(k);info.mode=0o600;info.size=len(v)
            tf.addfile(info,io.BytesIO(v))
    blob=b.getvalue();path=dst/(phase+'_'+sha(blob)[:12]+'.tar')
    if not path.exists():path.write_bytes(blob)
    require(path.read_bytes()==blob,'package changed')
    print(path.name,sha(blob))

if __name__=='__main__':build(sys.argv[1])
