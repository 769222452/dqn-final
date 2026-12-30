"""Verify the complete archive before importing any scientific records.

No extraction to arbitrary paths. No overwrite on resumption. Check both the
digest straight from Slurm storage and the manifest rebuilt on the workstation.
"""
from design52 import *
import tarfile
from pack52 import pack

def hashed(p):
    h=hashlib.sha256()
    with p.open('rb')as src:
        for part in iter(lambda:src.read(1<<20),b''):h.update(part)
    return h.hexdigest()

def unpack_all(cache,key,claimed):
    check(key.isidentifier() and key.startswith('p52_'),'package')
    info=read(cache/(key+'.json'))
    check(info['key']==key,'local receipt')
    spec=manifest(info['stage'])
    b=check_spec(spec)
    check(digest(b)==info['model'],'policy changed')
    binary=cache/(key+'.tgz')
    path=cache/(key+'_delivered.tar')
    check(hashed(binary)==info['tar'] and hashed(path)==claimed,'transfer corrupted')
    with tarfile.open(binary)as src, tarfile.open(path,mode='r:') as tar:
        seen=set()
        for f in tar:
            check((f.isdir()or f.isfile()) and f.name not in seen and '..'not in f.name and
                  not f.name.startswith('/') and '\\' not in f.name,'duplicate or untrusted member')
            seen.add(f.name)
        def get(k):
            f=tar.getmember(k)
            check(f.isfile() and f.size<50*2**20,'invalid member')
            return tar.extractfile(f).read()
        check(sha(get('bundle.sha256'))==info['bundle'] and get('spec52.json')==enc(spec),'return identity')
        check(get('bundle.sha256')==src.extractfile('bundle.sha256').read(),'transfer manifest')
        files={r.name:r for r in src if r.isfile()}
        for line in get('bundle.sha256').decode().splitlines():
            wanted,name=line.split('  ',1)
            check(name in files and sha(src.extractfile(name).read())==wanted,'source integrity '+name)
        meta=json.loads(get('result/linux.json'))
        h=meta['driver']['binding']
        expected=spec['training_binding']
        check(h['package']==info['bundle'] and h['actor']==expected['model'] and h['opening']==expected['open']
              and h['teacher']==expected['teacher'] and h['physics']==expected['physical'] and h['driver']==expected['driver']
              and h['cfg']==expected['cfg'],'crossed baseline')
        abi=meta['backend']['build']
        check(abi['source_sha256']==expected['backend']['build']['source_sha256'] and abi['system']=='Linux'
              and abi==json.loads(get('kernels/build.json')) and abi['sha256']==sha(get('kernels/paired_aero.so'))
              and meta['platform']=='Linux' and meta['backend']['mode']=='native'
              and meta['threads']==1 and meta['workers']==48,'runtime binding')
        job=get('submitted52').decode().strip()
        check(job.isdecimal() and get('started-'+job+'/exit').strip()==b'0','abnormal exit')
        done=json.loads(get('result/complete.json'))
        env=json.loads(get('result/machine_'+job+'.json'))
        log=get('result/work_'+job+'.jsonl')
        check(env['job']==job==done['job'] and env['workers']==48 and len(set(env['cpus']))>=48
              and done['platform']==digest(meta) and done['spec']==digest(spec) and done['log']==sha(log)
              and info['total']==done['total']==sum(done['workers'].values()),'run binding')
        batch=batches(spec,b,meta)
        check(set(done['seals'])==set(batch),'panel list')
        raw={}
        receipt={}
        for name,plan in batch.items():
            prefix='distill34/runs/'+name+'/'
            uid=digest(plan)
            rows=json.loads(get(prefix+'records.json'))
            check(enc(plan)==get(prefix+'plan.json'),'plan change')
            seal=dict(uid=uid,n=len(rows),records=digest(rows))
            check(seal==done['seals'][name] and enc(seal)==get(prefix+'seal.json'),'seal mismatch')
            allkeys={x['seed']+'_'+role for x in plan['tasks']for role in plan.get('roles',['J'])}
            check(set(rows)==allkeys,'missing case')
            for key0,r in rows.items():
                rawname='raw/'+uid[:20]+'/'+key0+'.xz'
                check(key0==r['seed']+'_'+r['method']==r['key'] and rawname not in raw,'mismatched case')
                buf=get(rawname)
                check(len(buf)==r['size'] and sha(buf)==r['sha'],'bad record '+key0)
                raw[rawname]=vault_file(uid,key0)
                receipt[(name,key0)]=r
        check(len(raw)==info['total'] and set(raw)=={i for i in seen if i.startswith('raw/') and i.endswith('.xz')},'unexpected evidence')
        counts=Counter()
        for i,line in enumerate(log.splitlines(),1):
            z=json.loads(line)
            name=z.pop('group')
            counts[str(z.pop('worker'))]+=1
            check(z.pop('n')==i and 0<z.pop('elapsed')<4*3600 and z.pop('stamp')>=env['start'] and
                  receipt.pop((name,z['key']))==z,'ledger')
        check(not receipt and dict(counts)==done['workers'],'ledger incomplete')
        # Only a fully sealed archive gets published. Original tar stays untouched.
        for name,dest in raw.items():
            if not dest.exists():check_space()
            atom(dest,get(name))
        for name in batch:
            for leaf in ('plan.json','records.json','seal.json'):
                atom(D/'runs'/name/leaf,get('distill34/runs/'+name+'/'+leaf))
            verified(name,True)
        proof=dict(package=info,archive=claimed,machine=env,run=done,linux=meta)
        save(D/'reports'/('receipt_'+info['stage']+'52.json'),proof)
        print('IMPORTED',key,job,done['total'],len(counts),round(done['elapsed_s'],2),flush=True)
if __name__=='__main__':unpack_all(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
