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
def group(m):return ROOT/'fixed' if m in ('final','reload')else ROOT
def get(m,k):return load(group(m)/'flights'/m/f'{k}.json.gz')['data']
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
    x=d['row'];b=a['row'];log=d['relay'];act=log['active'] or ['',None,ZERO]
    fc=act[1]or['',''];v=act[2]
    df=changes(a,d);tt=act[0]
    check(log['lift'][3]==a['relay']['lift'][3],'different initial truth')
    if tt!='':
        check(d['steps'][:int(tt/3)]==a['steps'][:int(tt/3)] and d['execution'][:int(tt/3)]==a['execution'][:int(tt/3)],'trajectory drift before action')
    if m=='base':
        prior=load(P0/'flights/base'/f'{k}.json.gz')
        check(prior['case']==CASES[k]and prior['digest']==digest(prior['data']),'prior')
        equivalent(d,prior['data'])
    return dict(k=k,split=CASES[k]['split'],role=m,targetD=x['target_range_km'],targetV=x['target_speed_mps'],
        hit=x['hit'],G=x['G'],dD=x['dD_km'],dV=x['dV_mps'],failed=x['failed'],category=x['failure_category'],
        physical=x['physical_violation'],t=x['t_end'],min_margin=x['min_margin'],switches=x['n_switches'],
        protection=x['protect_fraction'],seconds=x['wall_s'],score_time=x['controller']['inference_wall_s'],
        base_hit=b['hit'],base_G=b['G'],base_dD=b['dD_km'],base_dV=b['dV_mps'],gain=x['G']-b['G'],
        deltaD=x['dD_km']-b['dD_km'],deltaV=x['dV_mps']-b['dV_mps'],start=tt,predD=fc[0],predV=fc[1],
        regularization=v[0],duration=v[1],step_w=v[2],step_r=v[3],cl_blend=v[4],applied=v!=ZERO,
        initial_cl=log['lift'][2],calls=log['touched'],diff_calls=log['different'],path=position(d),
        dist=max(abs(x['dD_km'])/5,abs(x['dV_mps'])/25) if not x['failed']else None,**df)
def audit_tag(tag):
    new=tag in ('fit','reload','hold','dev')
    tree=ROOT/'fixed' if new else ROOT
    rec=load(tree/'receipts'/f'{tag}.json')
    protocol=load(tree/'protocol.json');key=digest(protocol)
    check(key==rec['protocol']and rec['tag']==tag,'receipt')
    check((protocol['original_key'] if new else key)=='491c7ae73210f943178142e85df4690988e54102561f958a337cd9336516f9cf','protocol')
    for f,h in protocol['files'].items():check(file_sha256((ROOT/'v1code'/f) if not new and f in ('checks.py','policy.py')else SRC/f)==h,'changed '+f)
    p=load(cloud.OUT/'policies/final.json')
    base={};rows=[]
    for m,summary_list in rec['records'].items():
        policy=load(tree/'policies'/f'{m}.json')
        for s in summary_list:
            k=s['seed'];file=tree/'flights'/m/f'{k}.json.gz';z=load(file);d=z['data']
            check(z['model']==digest(policy) and z['case']==CASES[k] and z['digest']==digest(d)and
                  z['key']==key and s==summary(k,d,file_sha256(file)),'receipt binding')
            validate(d,p,policy['rule'],k)
            if k not in base:base[k]=get('base',k)
            if m=='base' and new:equivalent(d,base[k])
            rows.append(row(k,m,d,base[k]))
    table(tag+'.csv',rows)
    print(tag,len(rows),Counter(x['category']for x in rows),'shapes changed',sum(x['n_shape']>0 for x in rows),
          'different paths',len(set((x['k'],x['path'])for x in rows)),flush=True)
    if tag in ('hold','dev','fit'):
        q=[x for x in rows if x['role']=='final']
        print('hits',sum(x['hit']for x in q),len(q),'gain',[x['k']%1000 for x in q if x['hit'] and not x['base_hit']],
              'loss',[x['k']%1000 for x in q if x['base_hit'] and not x['hit']],flush=True)
def rows(tag):
    out=read_csv(R/(tag+'.csv'))
    for r in out:
        for k,v in r.items():
            if v in ('True','False'):r[k]=v=='True'
            elif v and k not in ['split','role','category','path']:
                r[k]=float(v) if any(x in v for x in '.eE')else int(v)
    return out
if __name__=='__main__':
    for tag in sys.argv[1:]:audit_tag(tag)
