"""Audit all outcomes, independent of the training and simulation processes."""
from .run import *
from functools import lru_cache
from gates17.audit import compare
from gates17.confirm_check import D as HIST,CONF
from collections import Counter
import csv,io
R=ROOT/'review'
KEY='c2a623d933d0afdaf6629e77197099d6b4cf8d7fd5bbf557bae28bfd0b12c68a'
JOB='39778633'
RESUME='39779373'
TAGS=['probes','controls','reference','prior','replication']
REV='99a44dd97b45c8d5096a2cfa5c774404bd294d9d'
def table(name,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    c.atom(R/name,buf.getvalue().encode('utf-8-sig'))
def read(name):
    with (R/name).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))

def records(tag):
    d=load(ROOT/'receipts'/f'{tag}.json')
    check(d['protocol']==KEY and d['tag']==tag,'receipt')
    return d['records']

def index(tag):
    return {m:{r['seed']:r for r in v}for m,v in records(tag).items()}
def path(m,k):return ROOT/'flights'/m/f'{k}.json.gz'
@lru_cache(6)
def get(m,k):return load(path(m,k))['data']
@lru_cache(None)
def frozen():return pc.verify_policy(load(cloud.OUT/'policies/final.json'),cfg=c.CFG)
def examine(item):
    tag,m,o,r=item;k=r['seed']
    q=path(m,k);h=file_sha256(q);z=load(q);d=z['data']
    check(z['key']==KEY and h==r['sha256'] and z['role']==m and z['case']==C[k] and
          z['arm']==o and z['backbone']==PARENT and z['digest']==digest(d) and summary(k,d,h)==r,'bad flight')
    x=validate(k,o,frozen(),d)
    base={'probes':'zero','controls':'control'}.get(tag,'ref')
    b=d if m==base else get(base,k)
    log=d['audit'];a=b['audit'];est=log['protect']
    check(log['start'][-1]==a['start'][-1],'initial state')
    replay=''
    if k in CO and m in ('ref','priorw2'):
        mode='zero' if m=='ref'else 'w2'
        if not (HIST/'flights'/mode/f'{k}.json.gz').exists():
            check(mode=='w2','missing historical zero')
            mode='route'
        v=load(HIST/'flights'/mode/f'{k}.json.gz')
        check(v['key']==CONF and v['case']==C[k] and v['digest']==digest(v['data']) and
              v['mode']==('zero' if m=='ref' else 'w2'),'wrong historical mode')
        equivalent(v['data'],d);replay=mode
    if o['kind']=='energy':
        check(r['weak']==a['memory']['weak'],'different weak trigger')
        if not r['weak']:equivalent(b,d)
    if m=='control' and k in CORE:equivalent(get('zero',k),d)
    if tag=='controls' and m!='control' and k in CORE and r['weak']:equivalent(get(m[1:],k),d)
    if tag=='reference'and k in FOCUS:equivalent(get('control',k),d)
    pairs=list(zip(a['protect'],est))
    active=log['memory']['checks']
    return dict(tag=tag,arm=m,base=base,history=replay,**{k:v for k,v in r.items()if k!='times'},
        targetD=x['target_range_km'],targetV=x['target_speed_mps'],base_hit=b['row']['hit'],gain=x['G']-b['row']['G'],
        startCL=log['start'][1],trigger_count=len(active),enabled=' '.join(map(str,r['times'])),
        protected=sum(row[3]for row in est),guarded_both=sum(l[3]and e[3] for l,e in pairs),
        pre_changed=sum(abs(l[1]-e[1])>1e-10 for l,e in pairs),desired_changed=sum(abs(l[2]-e[2])>1e-10 for l,e in pairs),
        at_guard_max=max(row[4]for row in est),**compare(b,d))

def protocol():
    s=load(ROOT/'protocol.json')
    cases=[C[k]for k in sorted(set(CO)|set(NEW)|set(FOCUS))]
    check(digest(s)==KEY and s['spec']==SPEC and s['design']==digest(SPEC) and s['files']==inputs()and
          s['cases']==digest(cases) and load(ROOT/'cohorts.json')==cases and s['revision'].startswith(REV[:10]),'protocol')
    allocation=load(ROOT/f'allocation_{JOB}.json')
    check(len(set(allocation['affinity']))>=N and allocation['job']==JOB and allocation['protocol']==KEY,'allocation')
    return s

def plan(tag):
    if tag=='probes':return inventory(tag)
    short=shortlist(index('probes'))
    check(short==load(ROOT/'short.json'),'short')
    rule=freeze(short,index('controls'))
    check(rule==load(ROOT/'rule.json'),'rule')
    if tag=='controls':return inventory(tag,short)
    return inventory(tag,rule,index('reference')['ref'])

def check_group(tag):
    who=plan(tag)
    rec=records(tag)
    check(load(ROOT/'queues'/f'{tag}.json')==who and set(rec)==set(who)and
        all([r['seed']for r in rec[m]]==list(ks)for m,(_,ks)in who.items()),'incomplete queue')
    return [(tag,m,who[m][0],r)for m,v in rec.items()for r in v]
def main(tag):
    protocol();items=check_group(tag)
    with ProcessPoolExecutor(max_workers=4)as pool:
        rows=list(pool.map(examine,items,chunksize=8))
    table(tag+'.csv',rows)
    print('CHECKED',tag,len(rows),Counter(x['category']for x in rows),'replayed',sum(bool(x['history'])for x in rows))
def verify():
    s=protocol();end=load(ROOT/'complete.json');cc=ROOT/'cloud'
    check(s==load(cc/'preflight_test17.json')and (cc/'revision.txt').read_text().strip()==s['revision'] and
          (cc/'exit').read_text().strip()=='0' and (cc/'accounting.txt').read_text().startswith(RESUME+'|COMPLETED|96|')
          and (cc/f'slurm-{RESUME}.out').read_text().strip().endswith('VERIFIED_CONTINUATION'),'account')
    check(end['job']==RESUME and end['first']==JOB and end['protocol']==KEY and not end['accessed_test']and end['selection']==digest(load(ROOT/'rule.json')),'complete')
    check((cc/'prior_accounting.txt').read_text().startswith(JOB+'|CANCELLED') and end['first_receipted']==1206 and
          (cc/'job.id').read_text().strip().split(';')[0]==JOB and (cc/'resume.id').read_text().strip().split(';')[0]==RESUME,'resume')
    for line in (cc/'transport.sha256').read_text().splitlines():
        h,f=line.split()
        check(file_sha256(SRC/Path(f).name)==h,'transport hash')
    check(len(end['reused'])==len({(m,k)for m,k,_,_ in end['reused']})and
          all(file_sha256(path(m,k))==h for m,k,name,h in end['reused']),'staged records')
    seen=set()
    for tag in TAGS:
        items=check_group(tag)
        actual=read(tag+'.csv')
        check(len(items)==len(actual) and all((m,str(r['seed']),r['sha256'])==(y['arm'],y['seed'],y['sha256'])
              for (_,m,o,r),y in zip(items,actual,strict=True)),'local audit')
        seen.update(path(m,r['seed']) for _,m,_,r in items)
    check(len(seen)==end['flights'] and seen==set((ROOT/'flights').glob('*/*.json.gz')),'inventory')
    for tag in TAGS+['final']:
        h,name=(ROOT/'transfer'/(tag+'.sha256')).read_text().strip().split()
        check(h==file_sha256(ROOT.parent/name),'transfer')
    return end
if __name__=='__main__':main(sys.argv[1])