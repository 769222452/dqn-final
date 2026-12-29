"""Reconstruct both full P baselines; previous fit records never supply new return labels."""
from bench import *
import argparse
def tasks():
    old=V/'manifest33.json'
    check(sha(old.read_bytes())=='b377df6e218bbe0b64e60f0a6952d0d25e5e49a1a2528d921551b7d9b59acb2e','parent')
    h=read(old)
    for k in ('protocol.json','fresh_v2/frozen.json'):
        check(sha((V/k).read_bytes())==h[k],'task file')
    p=read(B/'evidence/pre32.json')
    check(sha((B/'evidence/pre32.json').read_bytes())=='f3a59fefd991c777ae1070209f52103d4f8fd83198ee5d7fa5d2fb2c6349f35a','selector32')
    rows=[];seen=set()
    def append(x,group):
        if x['seed'] in seen:return
        rows.append(dict(**normalized(x),source=group))
        seen.add(x['seed'])
    for r in read(V/'fresh_v2/frozen.json')['cases']:append(r,'v33_new16')
    for r in read(V/'protocol.json')['tasks']:append(r['x'],'v33_'+r['source'])
    for r in p['cases']:
        if r['panel']!='debug4':append(r,r['panel'])
    check(len(rows)==148 and len({(r['target_range_km'],r['target_speed_mps']) for r in rows})==148,'task identity')
    return rows
def baseline(uid,x,tag):
    return record(uid,x['seed']+'_'+tag,x,tag,lambda:ref(x,tag),lambda u:ref(x,tag,u))
def run(name,rows,n=5):
    plan=dict(mode='matched whole-flight full teacher and autonomous student P',binding=buildid(),
              adapter=sha(Path(__file__).read_bytes()),tasks=rows,roles=['T','I'])
    jobs=[(x,tag) for x in rows for tag in ('T','I')]
    pool_run(name,plan,baseline,jobs,n)
if __name__=='__main__':
    opt=argparse.ArgumentParser()
    opt.add_argument('--workers',type=int,default=5)
    opt.add_argument('--smoke',action='store_true')
    a=opt.parse_args()
    if a.smoke:run('smoke',tasks()[:1],2)
    else:run('historical',tasks(),a.workers)
