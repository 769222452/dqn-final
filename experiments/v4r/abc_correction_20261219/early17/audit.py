"""Audit actual trajectories and conditional controls. Read-only relative to the cloud simulation."""
from .search import *
import csv,io,sys
from collections import Counter
from pathlib import Path
R=ROOT/'review'
P0=Path(os.environ['P0S17_ROOT'])
def put(path,body):
    c.atom(path,body if isinstance(body,bytes)else body.encode('utf-8'))
def table(file,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    put(R/file,buf.getvalue().encode('utf-8-sig'))
def read_csv(path):
    with path.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def get(m,k):return load(ROOT/'flights'/m/f'{k}.json.gz')['data']
def position(d):return digest([r[2:6] for r in d['steps']])
def dif(x,y):return [j for j,(a,b)in enumerate(zip(x,y))if a!=b]
def changes(a,d):
    def compare(z1,z2,delay):
        i=dif(z1,z2)
        return (i[0]*delay if i else '',len(i))
    e,f=a['execution'],d['execution']
    j,n=compare([(r['source'],r['target'])for r in e],[(r['source'],r['target'])for r in f],3)
    b,m=compare([x[2:6]for x in a['steps']],[x[2:6]for x in d['steps']],3)
    q,p=compare([x['action']for x in a['requests']],[x['action']for x in d['requests']],12)
    l,h=compare([z['certified_cl']for z in e],[z['certified_cl']for z in f],3)
    return dict(first_shape=j,n_shape=n,first_state=b,n_state=m,first_request=q,n_requested=p,first_certcl=l,n_cl=h,
                switch_delta=d['row']['n_switches']-a['row']['n_switches'])
def row(k,m,d,a):
    x=d['row'];b=a['row'];log=d['relay'];act=log['active'] or ['',None,[0.,0,0.,0.,0.]]
    fc=act[1]or['',''];v=act[2]
    df=changes(a,d);tt=act[0]
    check(log['lift'][2]==a['relay']['lift'][2],'different initial truth')
    if tt!='':
        check(d['steps'][:int(tt/3)]==a['steps'][:int(tt/3)] and d['execution'][:int(tt/3)]==a['execution'][:int(tt/3)],'trajectory drift before action')
    if m=='base' and k in {v['scenario']['seed']for group in OLD_PANELS.values() for v in group}:
        prior=load(P0/'flights/base'/f'{k}.json.gz')
        check(prior['case']==CASES[k]and prior['digest']==digest(prior['data']),'prior')
        equivalent(d,prior['data'])
    return dict(k=k,split=CASES[k]['split'],role=m,targetD=x['target_range_km'],targetV=x['target_speed_mps'],
        hit=x['hit'],G=x['G'],dD=x['dD_km'],dV=x['dV_mps'],failed=x['failed'],category=x['failure_category'],
        physical=x['physical_violation'],t=x['t_end'],min_margin=x['min_margin'],switches=x['n_switches'],
        protection=x['protect_fraction'],seconds=x['wall_s'],score_time=x['controller']['inference_wall_s'],
        base_hit=b['hit'],base_G=b['G'],base_dD=b['dD_km'],base_dV=b['dV_mps'],gain=x['G']-b['G'],
        deltaD=x['dD_km']-b['dD_km'],deltaV=x['dV_mps']-b['dV_mps'],start=tt,predD=fc[0],predV=fc[1],
        regularization=v[0],duration=v[1],step_w=v[2],step_r=v[3],cl_blend=v[4],applied=tt!='',
        initial_cl=log['lift'][1],calls=log['touched'],diff_calls=log['different'],path=position(d),
        dist=max(abs(x['dD_km'])/5,abs(x['dV_mps'])/25) if not x['failed']else None,**df)
def audit_tag(tag,part=0,total=1):
    from .run import check_prefix
    rec=load(ROOT/'receipts'/f'{tag}.json')
    protocol=load(ROOT/'protocol.json');key=digest(protocol)
    check(key==rec['protocol']and rec['tag']==tag,'receipt')
    check(protocol['search']==SPEC and digest(PANELS)==protocol['cohorts'],'plan or cohort drift')
    for f,h in protocol['files'].items():check(file_sha256(SRC/f)==h,'changed '+f)
    p=load(cloud.OUT/'policies/final.json')
    base={};rows=[]
    chosen=load(ROOT/'selection.json')if tag!='baseline' else None
    for j,(m,summary_list) in enumerate(sorted(rec['records'].items())):
        if j%total!=part:continue
        policy=load(ROOT/'policies'/f'{m}.json')
        expected=ids('fit' if tag in ['baseline','actions','fit'] else tag)if tag!='reload'else None
        if expected is not None:check([r['seed']for r in summary_list]==expected,'missing/duplicate case')
        for s in summary_list:
            k=s['seed'];file=ROOT/'flights'/m/f'{k}.json.gz';z=load(file);d=z['data']
            check(z['role']==m==policy['role'] and z['model']==digest(policy) and z['case']==CASES[k] and z['digest']==digest(d)and
                  z['key']==key==policy['key'] and s==summary(k,d,file_sha256(file)),'receipt binding')
            validate(d,p,policy['rule'],k)
            if k not in base:base[k]=get('base',k)
            if not d['relay']['active']:equivalent(d,base[k])
            else:check_prefix(d,base[k],int(d['relay']['active'][0]))
            if tag=='fit':equivalent(d,get(chosen['train']['picked'][ids('fit').index(k)],k))
            if tag=='reload':equivalent(d,get('final',k))
            rows.append(row(k,m,d,base[k]))
        print(tag,m,len(summary_list),sum(r['hit']for r in summary_list),flush=True)
    return rows
def rows(tag):
    out=read_csv(R/(tag+'.csv'))
    for r in out:
        for k,v in r.items():
            if v in ('True','False'):r[k]=v=='True'
            elif v and k not in ['split','role','category','path','policy','ref_sha']:
                r[k]=float(v) if any(x in v for x in '.eE')else int(v)
    return out
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    for tag in sys.argv[1:]:
        if tag=='actions':
            with ProcessPoolExecutor(4,mp_context=get_context('spawn'))as pool:
                tasks=[pool.submit(audit_tag,tag,i,4)for i in range(4)]
                records=sorted([r for f in tasks for r in f.result()],key=lambda r:(r['role'],r['k']))
        else:records=audit_tag(tag)
        table(tag+'.csv',records)
        print(tag,len(records),Counter(x['category']for x in records),'shapes changed',sum(x['n_shape']>0 for x in records),
              'different paths',len(set((x['k'],x['path'])for x in records)),flush=True)
