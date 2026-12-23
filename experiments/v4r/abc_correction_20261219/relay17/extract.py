"""Extract files by allowlist, checking transport hash and prior local snapshots."""
import sys,re,tarfile
from .policy import ROOT,check,c,load,file_sha256
JOB='39772946'
def extract(tag,h):
    check(tag in ['baseline','actions','paired','final'] and re.fullmatch(r'[a-f0-9]{64}',h),'arguments')
    f=ROOT.parent/f'evidence_{JOB}_{tag}.tar'
    check(file_sha256(f)==h,'archive')
    seen=set()
    with tarfile.open(f,'r:')as t:
        for n in t:
            a=n.name
            check(n.isreg() and 0<=n.size<32*1024**2 and a not in seen and '..'not in a and
                  re.fullmatch(r'flights/[a-zA-Z0-9]+/[0-9]+\.json\.gz|(?:(?:receipts|policies)/)?[a-zA-Z0-9_]+\.json|cloud/[a-zA-Z0-9][a-zA-Z0-9._-]*',a),'bad member')
            seen.add(a);b=t.extractfile(n).read()
            check(n.size==len(b),'size')
            c.atom(ROOT/a,b)
    want={'baseline':120,'paired':443,'final':741}.get(tag)
    if tag=='actions':
        rows=load(ROOT/'receipts/actions.json')['records']
        check(len(rows)==26,'action types')
        want=26*len(rows['a00'])
    check(sum(x.startswith('flights/')for x in seen)==want,'bad file count')
    c.atom(ROOT/'transfer'/(tag+'.sha256'),(h+'  '+f.name+'\n').encode())
    print(tag,len(seen),want,'extracted')
if __name__=='__main__':extract(*sys.argv[1:])
