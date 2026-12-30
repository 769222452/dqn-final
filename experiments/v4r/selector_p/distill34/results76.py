"""Read-only verifier of content-addressed T6 receipts and paired trajectory endpoints."""
from bench import *
import re,tarfile
import pulse76
from design76 import ROOT
STORE=Path(os.environ.get('P76_DATA',r'E:/P76_research_20261230'))
def bundle(tag):
    check(re.fullmatch('[a-z][a-z0-9_]+',tag),'bad stage')
    spec=read(ROOT/(tag+'.json'))
    check(spec['name']==tag and spec['parent']==pulse76.FROZEN,'experiment')
    keys=[f for f in STORE.glob('p76_'+tag+'_*.json') if re.fullmatch('p76_'+tag+'_[a-f0-9]{12}',f.stem)]
    valid=[read(p) for p in keys if (STORE/(p.stem+'_receipts.tar')).exists() and read(p)['study']==digest(spec)]
    check(len(valid)==1,'expected one completed transport '+tag)
    return spec,valid[0]
def verify_row(u):
    check(all(math.isfinite(u[k]) for k in ('d','v','G','time','margin','q_margin','q_peak_kpa','sim_s','extra_s')),
          'nonfinite endpoint')
    check(0<u['time']<=1200 and u['certificates']>=u['passed']>=0 and u['sim_s']>=0 and u['extra_s']>=0,'clock')
    check(u['hit']in (0,1) and u['violation']in(0,1) and
       bool(u['hit'])==(u['time']==1200 and u['final_signal']=='END' and abs(u['d'])<=5 and abs(u['v'])<=25),'hit')
    check(not (u['violation'] and u['hit']) and bool(u['violation'])==bool(u['violations']),'violation')
    check(math.isclose(1.-u['q_peak_kpa']/80.,u['q_margin'],abs_tol=1e-9)and
          (u['q_peak_kpa']<=80 or u['violation']),'pressure')
    check(u['size']>0 and all(re.fullmatch('[0-9a-f]{64}',u[k])for k in ('sha','actions','plant','sequence')),'sha')
    check(u['reason']!='COMPLETED_HIT' or u['hit'],'contradictory result')
    if u['hit']:check(u['reason']=='COMPLETED_HIT','missing hit')
    if 'obs'in u:
        check(all(len(o)==30 and len(a)==6 and len(b)==6 and
                  all(math.isfinite(x) for x in o+a+b) for o,a,b in u['obs']),'obs')
def load76(tag,verbose=False):
    spec,receipt=bundle(tag)
    key=receipt['key']
    check(sha((STORE/(key+'.tgz')).read_bytes())==receipt['tar'],'transport')
    path=STORE/(key+'_receipts.tar')
    with tarfile.open(path)as tar:
        check(len(tar.getnames())==len(set(tar.getnames())),'duplicate tar entry')
        def text(k):return tar.extractfile(k).read()
        def fetch(k):return json.loads(text(k))
        stamp=fetch('result/identity.json')
        pending=fetch('result/complete.json')
        job=text('submitted76').decode().strip().split(';')[0]
        check(job.isdecimal() and job==pending['job'] and text('started-'+job+'/exit').strip()==b'0','allocation')
        check(pending['stamp']==stamp and pending['uid']==digest(stamp) and fetch('study76.json')==spec,'case identity')
        check(sha(text('bundle.sha256'))==stamp['bundle']==receipt['bundle'] and stamp['study']==digest(spec),'manifest')
        linux=fetch('result/linux.json')
        check(digest(linux)==stamp['platform'] and linux['workers']==48 and linux['threads']==1 and
              linux['backend']['build']['sha256']=='b6bc9b5250105af584eb459cb2a5773877da2ef792ee39ef54454c0b9111b2c8','platform')
        check(len(fetch('result/machine_'+job+'.json')['cpus'])>=48,'affinity')
        buf=text('result/records.json.gz')
        check(sha(buf)==pending['gz'],'gzip')
        data=json.loads(gzip.decompress(buf))
        check(digest(data)==pending['records'] and len(data)==len(spec['tasks'])*len(spec['arms'])==
              pending['total']==receipt['n']==sum(pending['workers'].values()),'incomplete')
        check(sum(r['size'] for r in data.values())==pending['raw_bytes'],'raw bytes')
        check('P76_SEALED' in text('slurm-'+job+'.out').decode(),'missing completion')
    out={}
    for x in spec['tasks']:
        s=x['seed']
        check(s not in out,'duplicate seed')
        out[s]={}
        for a in spec['arms']:
            k=s+'_'+a
            r=data[k]
            check(r['key']==k and r['seed']==s and r['tile']==x['tile'] and r['method']==a and
                   r['task']==x['task'] and a not in out[s],'row identity')
            verify_row(r)
            out[s][a]=r
    if verbose:
        print(tag,job,len(out),len(data),len(pending['workers']),round(pending['elapsed'],2),pending['records'])
    return spec,pending,out

def compare(a,b):
    return dict(win=int(b['hit'] and not a['hit']),loss=int(a['hit'] and not b['hit']),
           dq=b['q_peak_kpa']-a['q_peak_kpa'],adv=b['G']-a['G'],new_violation=int(b['violation']>a['violation']),
           new_early=int(b['time']<1200<=a['time']),new_reject=int(b['reason'].endswith('_REJECTED') and
          not a['reason'].endswith('_REJECTED')),changed=int(a['actions']!=b['actions']),
           moved=int(a['plant']!=b['plant']))

def summary(pairs):
    check(pairs,'empty')
    rows=[compare(a,b)for a,b in pairs]
    return dict(n=len(rows),hit=sum(b['hit']for a,b in pairs),ref=sum(a['hit']for a,b in pairs),
        **{k:sum(r[k] for r in rows) for k in rows[0]},violations=sum(b['violation'] for a,b in pairs))

if __name__=='__main__':load76(sys.argv[1],True)
