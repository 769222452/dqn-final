"""Portable verification from the archived receipts, with the Python standard library.

Run python recount86.py PATH_TO_EVIDENCE_ZIP. No simulator is started.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import gzip,io,json,math,sys,tarfile,zipfile,lzma

def integrity(ok,label):
    if not ok:raise ValueError(label)

def sha(b):
    return sha256(b).hexdigest()
def digest(x):
    return sha(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False,
                          ensure_ascii=False).encode())
def mapping(kv):
    out=dict(kv)
    integrity(len(kv)==len(out),'duplicate key')
    return out
def js(b):
    return json.loads(b,object_pairs_hook=mapping)
def validate(r,k,x,a):
    integrity(r['key']==k and r['method']==a and all(r[t]==x[t]for t in ('seed','tile','task')),'case or arm mismatch')
    integrity(all(type(r[t]) is int and r[t]in(0,1)for t in ('hit','violation')),'flag')
    integrity(all(math.isfinite(r[t]) for t in ('time','d','v','q_peak_kpa','G')),'nonfinite')
    integrity(0<r['time']<=1200 and r['q_peak_kpa']>=0 and (r['q_peak_kpa']<=80 or r['violation']),'constraint accounting')
    integrity(bool(r['violation'])==bool(r['violations']),'mismatched attribution')
    end=r['time']==1200 and r['final_signal']=='END' and not r['violation']
    h=end and abs(r['d'])<=5 and abs(r['v'])<=25
    integrity(h==bool(r['hit'])==(r['reason']=='COMPLETED_HIT'),'hit mismatch')
    if end:
        integrity(r['passed']==r['certificates']==400,'execution')
        integrity(r['reason']==('COMPLETED_HIT'if h else 'COMPLETED_MISS'),'terminal class')
    if h:integrity(r['G']==1,'hit return')
    return r
def stage(z,name):
    root='receipts/'
    rec=js(z.read(root+name+'.json'))
    integrity(rec['key']==name and sha(z.read(root+name+'.tgz'))==rec['tar'],'input bundle')
    with tarfile.open(fileobj=io.BytesIO(z.read(root+name+'_receipts.tar')))as f:
        integrity(len(set(f.getnames()))==len(f.getnames()),'duplicate archive member')
        def get(k):return f.extractfile(k).read()
        spec=js(get('study76.json'));done=js(get('result/complete.json'));stamp=js(get('result/identity.json'))
        job=get('submitted76').decode().strip().split(';')[0]
        integrity(job.isdecimal() and done['job']==job and get('started-'+job+'/exit').strip()==b'0','unfinished')
        integrity(sha(get('bundle.sha256'))==stamp['bundle']==rec['bundle'],'package digest')
        integrity(spec['name']==rec['name'] and digest(spec)==stamp['study']==rec['study'],'input identity')
        integrity(stamp==done['stamp'] and digest(stamp)==done['uid'],'receipt identity')
        integrity(js(z.read('reports/stage76/'+spec['name']+'.json'))==spec,'local study')
        data=get('result/records.json.gz')
        integrity(sha(data)==done['gz'],'gzip digest')
        rows=js(gzip.decompress(data))
        integrity(digest(rows)==done['records'] and sum(r['size'] for r in rows.values())==done['raw_bytes'],'data digest')
    seeds=[x['seed']for x in spec['tasks']]
    arms=spec['arms']
    integrity(len(seeds)==len(set(seeds)) and len(arms)==len(set(arms)),'repeat')
    integrity(len(seeds)*len(arms)==len(rows)==done['total']==rec['n']==sum(done['workers'].values()),'denominator')
    hits=Counter()
    for x in spec['tasks']:
        for a in arms:
            k=x['seed']+'_'+a
            r=validate(rows[k],k,x,a)
            hits[a]+=r['hit']
    for loc in z.namelist():
        if not loc.startswith(root+name+'_') or not loc.endswith('.tar') or loc.endswith('_receipts.tar'):continue
        with tarfile.open(fileobj=io.BytesIO(z.read(loc))) as source:
            items=source.getmembers()
            integrity(len(items)>0 and len({q.name for q in items})==len(items),'duplicate raw')
            for item in items:
                key=Path(item.name).stem
                integrity(item.isfile() and item.name=='raw/'+done['uid'][:20]+'/'+key+'.xz','wrong raw path')
                content=source.extractfile(item).read()
                integrity(sha(content)==rows[key]['sha'] and len(content)==rows[key]['size'],'unbound raw')
                u=js(lzma.decompress(content))
                integrity(u['stamp']['uid']==done['uid'] and u['stamp']['key']==key,'raw identity')
                data=u['body']['data']
                integrity(digest([data[k]for k in ('plans','requests','execution','steps')])==rows[key]['sequence'],'flight sequence')
    return spec,rows,hits,done

def pair(rows,seeds,a,b):
    values=Counter()
    gain=[]
    rejected={'EXECUTION_REJECTED','CERTIFICATION_REJECTED'}
    for s in seeds:
        r=rows[s+'_'+a];q=rows[s+'_'+b]
        values['rescued']+=q['hit']>r['hit']
        values['lost']+=q['hit']<r['hit']
        values['new_violation']+=q['violation']>r['violation']
        values['new_q']+=r['q_peak_kpa']<=80<q['q_peak_kpa']
        values['new_reject']+=q['reason']in rejected and r['reason']not in rejected
        values['new_early']+=q['time']<1200<=r['time']
        values['changed']+=q['plant']!=r['plant']
        gain.append(q['G']-r['G'])
    values['mean_gain']=math.fsum(gain)/len(seeds)
    return dict(values)

def audit(path):
    with zipfile.ZipFile(path)as z:
        manifest=js(z.read('manifest.json'))
        integrity(len(z.namelist())==len(set(z.namelist()))and set(z.namelist())==set(manifest['files'])|{'manifest.json'},'extra files')
        for k,v in manifest['files'].items():integrity(sha(z.read(k))==v,'alteration '+k)
        total=0;known=set();names=[]
        for role in manifest['runs']:
            spec,records,hits,done=stage(z,role)
            name=spec['name'];names.append(name)
            total+=len(records)
            seeds=[x['seed']for x in spec['tasks']]
            if name in ('learn','dev','refine','check'):
                integrity(not known.intersection(seeds),'split overlap')
                known.update(seeds)
                count=Counter(x['tile']for x in spec['tasks'])
                integrity(len(count)==136 and len(set(count.values()))==1,'grid balance')
            print(name,done['job'],len(records),{k:hits[k]for k in hits if k in ('I','T','J','G','K','F','L','A')})
            if name in ('dev','refine','check'):
                for a,b in [('J','F'),('J','K'),('F','K'),('J','L'),('F','L'),('T','L'),('I','L')]:
                    if a in hits and b in hits:print(' ',a,'->',b,pair(records,seeds,a,b))
            if name=='verify':
                cases=['764380'+t for t in ['058','188','391','481','499','741','933','941']]
                gap=[sum(records[s+'_'+a]['hit']for s in cases) for a in ('J','F','K')]
                integrity(gap==[0,5,8],'old eight')
                print(' Historical 8, J/F/K',gap)
        integrity(len(names)==len(set(names)) and total==manifest['n'],'study total')
        print('VERIFIED',manifest['revision'],total)
if __name__=='__main__':audit(Path(sys.argv[1]))
