"""Offline integrity and paired endpoint check. Usage: python verify_archive.py file.zip"""
import json,hashlib,sys,zipfile,gzip
from collections import Counter
def sha(b):return hashlib.sha256(b).hexdigest()
def ensure(test):
    if not test:raise ValueError('evidence validation failed')
def verify(p):
    with zipfile.ZipFile(p) as z:
        def obj(name):
            b=z.read(name)
            return json.loads(gzip.decompress(b)if name.endswith('.gz') else b)
        members=obj('manifest.json')['files']
        ensure(len(z.namelist())==len(set(z.namelist()))==len(members)+1)
        for name,h in members.items():ensure(sha(z.read(name))==h)
        proto=obj('protocol.json');current=obj('raw/receipt.json')
        results=obj('review/review.json');rec=current['records']
        roster={t['scenario']['seed']:t for t in proto['cases']}
        def endpoint(d,k):
            u=d['steps'][-1];r=d['row'];t=roster[k]['target']
            dr=u[5]/1000-t['range_km'];dv=u[3]-t['speed_mps']
            ok=(u[1]==1200 and u[12]=='END' and not r['physical_violation'] and len(d['execution'])==400 and abs(dr)<=5 and abs(dv)<=25)
            ensure((dr,dv,ok,k)==(r['dD_km'],r['dV_mps'],r['hit'],r['seed']))
            return ok
        base={}
        for k,t in roster.items():
            v=obj('reference/flights/final/'+str(k)+'.json.gz')
            ensure(v['case']==t and v['model']==proto['policy'])
            base[k]=endpoint(v['data'],k)
        ensure(len(roster)==120 and sum(base.values())==101)
        ensure(len(rec)==len(set((m,k)for m,k,*_ in rec))==756 and sorted(proto['jobs'])==sorted(r[:2]for r in rec))
        gains=set();cats=Counter();pairs={m:Counter()for m in proto['all120']}
        for m,k,hit,cat,dd,dv,sec,pid,h in rec:
            name=f'raw/flights/{m}/{k}.json.gz'
            ensure(members[name]==h)
            v=obj(name);d=v['data'];r=d['row']
            ensure(v['case']==roster[k] and v['policy']==proto['policy']and v['job']==current['key'])
            ensure(hit==endpoint(d,k) and (cat,dd,dv,sec)==(r['failure_category'],r['dD_km'],r['dV_mps'],r['wall_s']))
            cats[cat]+=1
            if m in pairs:pairs[m][(base[k],hit)]+=1
            if hit and not base[k]:gains.add(k)
        ensure(cats==results['categories'] and gains==set(obj('review/explain.json')['current_hits']))
        for m,count in pairs.items():
            ensure(count[False,True]==results['methods'][m]['gained'] and count[True,False]==results['methods'][m]['lost'])
        print('VERIFIED',len(members),'members',len(rec),'flights',len(gains),'distinct diagnostic recoveries')
if __name__=='__main__':verify(sys.argv[1])