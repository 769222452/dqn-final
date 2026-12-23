"""Check a uniquely identified Slurm archive and extract immutable files."""
import sys,tarfile,re,hashlib
from .design import ROOT,check,c,load,file_sha256,jobs
def receive(job,sha):
    check(job.isnumeric() and re.fullmatch(r'[a-f0-9]{64}',sha),'bad argument')
    archive=ROOT/f'result_{job}.tar'
    check(file_sha256(archive)==sha,'transfer damage')
    raw=ROOT/'raw'
    seen=set()
    with tarfile.open(archive,'r:') as t:
        for info in t:
            if info.isdir():continue
            f=info.name
            check(info.isreg()and f not in seen and info.size<64*1024**2 and
                  re.fullmatch(r'flights/[a-zA-Z0-9]+/[0-9]+\.json\.gz|meta\.json|receipt\.json|cloud/[a-zA-Z0-9][a-zA-Z0-9._-]*',f),'unsafe archive')
            seen.add(f)
            data=t.extractfile(info).read()
            check(len(data)==info.size,'size')
            c.atom(raw/f,data)
    check(load(raw/'meta.json')['job']==job and (raw/'cloud/job.id').read_text().strip().split(';')[0]==job,'job')
    check(job+'|COMPLETED|96|' in (raw/'cloud/accounting.txt').read_text(),'Slurm did not complete')
    check((raw/'cloud/exit').read_text().strip()=='0' and (raw/'cloud'/f'slurm-{job}.out').read_text().rstrip().endswith('VERIFIED_RANGE9'),'unfinished')
    check(len([n for n in seen if n.startswith('flights/')])==len(jobs()),'file count')
    c.atom(raw/'cloud'/f'result_{job}.sha256',(sha+'  '+archive.name+'\n').encode())
    print(job,sha,len(seen))
if __name__=='__main__':receive(*sys.argv[1:])