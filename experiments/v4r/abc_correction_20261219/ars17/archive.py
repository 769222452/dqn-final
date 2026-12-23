"""Package the pilot in a read-only evidence archive and verify each member after writing."""
import hashlib, os, re, subprocess, zipfile, json, tempfile, gzip
from pathlib import Path
from .verify_pairs import require, read, digest
from .report import ROOT, scope

SRC=Path(__file__).resolve().parent
TARGET=ROOT.parent/'center17_ars17_v15_pilot_20261223.zip'
def git(*args):
    return subprocess.check_output(['git',*args],cwd=SRC).decode().strip()
def sha(b):return hashlib.sha256(b).hexdigest()
def get_inputs():
    q,rows,ok,dg=scope()
    require(not git('status','--porcelain','--','.'),'uncommitted code')
    config=read(ROOT/'protocol.json')
    items={}
    def add(name,f):
        require(name not in items and f.is_file() and not f.is_symlink(),name)
        items[name]=f
    for f in SRC.iterdir():
        if f.suffix in ('.py','.md'):
            add('ars17/'+f.name,f)
    for name,h in config['code'].items():
        require(sha((SRC.parent/name).read_bytes())==h,'source drift')
        if not name.startswith('ars17/'):add('context/'+name,SRC.parent/name)
    parent=ROOT.parent/'gen15/verified/morph/policy_v15.json'
    require(sha(parent.read_bytes())=='6b90707bc04dc28a250e29bc80eb1b136224e7c0711525b817a072d8c35d6799','wrong v15')
    add('policies/v15.json',parent)
    for f in (ROOT/'policies').glob('*.json'):add('policies/'+f.name,f)
    require(sum(name.startswith('policies/')for name in items)==39,'policy count')
    for f in (ROOT/'flights').glob('*/*.json.gz'):add(f.relative_to(ROOT).as_posix(),f)
    require(sum(name.startswith('flights/')for name in items)==1001,'incomplete flights')
    for name in ('protocol.json','cohorts.json','fit_baseline.json','search_design.json','eval_design.json',
                 'batches.json','frozen.json','release.json','diagnostics.json','unit.txt','实验报告.md','配对结果.html','timing.json'):
        add(name,ROOT/name)
    for i in range(1,5):
        name=f'round{i:02}.json'
        add(name,ROOT/name)
    for s in q:
        for end in ('_pairs.csv','_report.json'):
            add(s+end,ROOT/(s+end))
    for base in ('base','design','eval_design','train','eval','audit','diag','report'):
        for suffix in ('.log','.err'):
            file=ROOT/(base+suffix)
            require(suffix!='.err' or file.stat().st_size==0,'inspect errors '+base)
            add(file.name,file)
    require('OK' in (ROOT/'unit.txt').read_text(encoding='utf-8-sig'),'unit results')
    return items

def scan(name,buf):
    if name.endswith('.gz'):buf=gzip.decompress(buf)
    text=buf.decode('utf-8-sig')
    # Heuristic scan, never echo the match.
    patterns=(r'(?i)https?://[^/:\s]+:[^/\s]+@',r'(?i)\b(?:password|token|secret|api_key|mp_pw)\b\s*[:=]\s*["\x27]?[a-z0-9+/_-]{8,}',
              r'-----BEGIN [A-Z ]*PRIVATE KEY-----\n',r'\b(?:gh[pousr]_|github_pat_)[0-9A-Za-z_]{20,}',r'(?i)authorization:\s*bearer\s+[a-z0-9\.\-_]{10,}')
    require(not any(re.search(p,text)for p in patterns),'credential scan '+name)
def verify(f):
    with zipfile.ZipFile(f)as z:
        require(z.testzip() is None,'CRC')
        manifest=json.loads(z.read('manifest.json'))
        require(len(set(z.namelist()))==len(z.namelist()) and set(z.namelist())==set(manifest['members'])|{'manifest.json'},'inventory')
        for name,h in manifest['members'].items():
            require(sha(z.read(name))==h,'changed member '+name)
        print('Verified',len(manifest['members']),'members',manifest['commit'])
    return sha(f.read_bytes())

def main():
    members=get_inputs()
    index={name:sha(f.read_bytes())for name,f in sorted(members.items())}
    manifest=dict(commit=git('rev-parse','HEAD'),experiment_code=git('log','-1','--format=%H','--','search.py'),
                  physics=read(ROOT/'protocol.json')['core'],members=index,format='ars17-pilot/1',
                  verification='From extracted folder, set ARS17_ROOT to this folder and run python -B -m ars17.verify_pairs fit hold dev',
                  scope='Pilot code, evidence, local reference snapshot and model files. Running new flights needs the external compiled simulator and original experiment directories.')
    if TARGET.exists():
        with zipfile.ZipFile(TARGET)as z:require(json.loads(z.read('manifest.json'))==manifest,'existing archive differs')
        h=verify(TARGET)
    else:
        with tempfile.TemporaryDirectory(dir=ROOT)as tmp:
            f=Path(tmp)/TARGET.name
            with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5)as z:
                for name,item in sorted(members.items()):
                    b=item.read_bytes()
                    scan(name,b)
                    z.writestr(name,b,compress_type=zipfile.ZIP_STORED if name.endswith('.gz')else zipfile.ZIP_DEFLATED)
                z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
            h=verify(f)
            os.link(f,TARGET)
    checksum=TARGET.with_suffix('.zip.sha256')
    value=h+'  '+TARGET.name+'\n'
    if checksum.exists():require(checksum.read_text(encoding='ascii')==value,'different checksum')
    else:
        with checksum.open('x',encoding='ascii',newline='\n') as stream:stream.write(value)
    require(sha(TARGET.read_bytes())==h,'outer checksum')
    print(TARGET.name,TARGET.stat().st_size,h)

if __name__=='__main__':main()
