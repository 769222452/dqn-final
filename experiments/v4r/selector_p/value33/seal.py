"""Local archival manifest for the standalone research directory."""
from pilot import D,sha,check,read,enc,save
import sys
def verify(create=False):
    p=D/'manifest33.json'
    if create:
        paths=[f for f in D.rglob('*') if f.is_file() and f!=p
               and not {'__pycache__','mpl_cache'}.intersection(f.relative_to(D).parts) and f.suffix!='.part']
        check(len(list((D/'raw').glob('*/*.gz')))==112,'flight count')
        check(len(list((D/'fresh_v2/raw').glob('*/*.gz')))==32 and (D/'fresh_v2/summary.csv').is_file(),'fresh count')
        rows={x.relative_to(D).as_posix():sha(x.read_bytes()) for x in sorted(paths)}
        save(p,enc(rows))
    files=read(p)
    check(sum(k.startswith('raw/') and k.endswith('.gz') for k in files)==112,'manifest')
    check(sum(k.startswith('fresh_v2/raw/') and k.endswith('.gz') for k in files)==32,'additional records')
    for k,h in files.items():
        check(D in (D/k).resolve().parents and sha((D/k).read_bytes())==h,'crc mismatch '+k)
    print('OK',len(files),'files',sha(p.read_bytes()))
if __name__=='__main__':verify(sys.argv[1:]==['--create'])
