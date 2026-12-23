"""Extract files by allowlist, checking transport hash and prior local snapshots."""
import sys,re,tarfile
from .design import ROOT,check,c,load,file_sha256
def extract(JOB,tag,h):
    check(re.fullmatch('[0-9]+',JOB),'invalid job')
    check(tag in ['probes','controls','reference','prior','replication','final'] and re.fullmatch(r'[a-f0-9]{64}',h),'arguments')
    f=ROOT.parent/f'evidence_{JOB}_{tag}.tar'
    check(file_sha256(f)==h,'archive')
    seen=set()
    with tarfile.open(f,'r:')as t:
        for n in t:
            a=n.name
            check(n.isreg() and 0<=n.size<32*1024**2 and a not in seen and '..'not in a and
                  re.fullmatch(r'flights/[a-zA-Z0-9]+/[0-9]+\.json\.gz|(?:(?:receipts|queues)/)?[a-zA-Z0-9_]+\.json|cloud/[a-zA-Z0-9][a-zA-Z0-9._-]*',a),'bad member')
            seen.add(a);b=t.extractfile(n).read()
            check(n.size==len(b),'size')
            c.atom(ROOT/a,b)
    want=0 if tag=='final' else sum(map(len,load(ROOT/'receipts'/(tag+'.json'))['records'].values()))
    check(sum(x.startswith('flights/')for x in seen)==want,'bad file count')
    c.atom(ROOT/'transfer'/(tag+'.sha256'),(h+'  '+f.name+'\n').encode())
    print(tag,len(seen),want,'extracted')
if __name__=='__main__':extract(*sys.argv[1:])
