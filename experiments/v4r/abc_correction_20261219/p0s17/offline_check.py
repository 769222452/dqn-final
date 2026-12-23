"""Run with Python 3.10+ on the delivered zip, without the simulator or external packages."""
import gzip, hashlib, json, sys, zipfile
from collections import Counter
def check(p):
    if not p: raise ValueError('evidence mismatch')
def sha(b):return hashlib.sha256(b).hexdigest()
def verify(path):
    with zipfile.ZipFile(path) as z:
        def obj(k):
            b=z.read(k)
            if k.endswith('.gz'):b=gzip.decompress(b)
            return json.loads(b)
        idx=obj('manifest.json')
        hashes=idx['files']
        check(len(z.namelist())==len(set(z.namelist()))==len(hashes)+1)
        for name,h in hashes.items():check(sha(z.read(name))==h)
        c=obj('output/complete.json');p=obj('output/protocol.json');f=obj('output/frozen.json')
        check(c['trained']==f['run']==idx['protocol']and c['model']==f['sha256']and p['parent']==f['backbone']['sha256'])
        check(c['flights']==2803 and c['accessed_test']==False and c['job']==idx['job'])
        co=obj('output/cohorts.json')
        cases={r['scenario']['seed']:r for sp in co.values() for r in sp}
        ids={s:[r['scenario']['seed']for r in co[s]]for s in co}
        check(len(cases)==280 and [len(ids[g])for g in ('fit','hold','dev')]==[120,40,120])
        heard=set();panels={}
        for label in ('baseline','train1','train2','train3','train4','fit','reload','hold','dev'):
            batch=obj('output/receipts/'+label+'.json')
            check(batch['protocol']==c['trained'] and batch['tag']==label)
            ks=ids[label]if label in ('hold','dev')else ids['fit'][:3]if label=='reload'else ids['fit']
            for role,rows in batch['records'].items():
                check(ks==[r['seed']for r in rows])
                policy=obj('output/policies/'+role+'.json')
                check(policy['parent']==p['parent']and policy['key']==c['trained'])
                if role in ('reload','final'):check(policy['experts']==f['experts'])
                flags=[]
                for r in rows:
                    k=r['seed'];name=f'output/flights/{role}/{k}.json.gz'
                    check((role,k)not in heard and hashes[name]==r['sha256'])
                    heard.add((role,k))
                    u=obj(name);d=u['data'];a=d['row']
                    check(u['role']==role and u['case']==cases[k] and u['key']==c['trained'] and a['seed']==k)
                    t=cases[k]['target'];end=d['steps'][-1]
                    dx=end[5]/1000-t['range_km'];dv=end[3]-t['speed_mps']
                    done=end[1]==1200 and end[-1]=='END' and len(d['execution'])==400 and not a['physical_violation']
                    hit=done and abs(dx)<=5 and abs(dv)<=25
                    check((dx,dv,hit,a['G'],a['failure_category'])==(r['dd'],r['dv'],r['hit'],r['G'],r['category']))
                    check((dx,dv,hit)==(a['dD_km'],a['dV_mps'],a['hit']))
                    flags.append(hit)
                panels[label,role]=flags
        check(len(heard)==2803)
        report=obj('output/review/统计.json')
        for s in ('hold','dev'):
            print(s,end=' ')
            for role in ('base','open','feedback','final'):
                n=sum(panels[s,role])
                check(report['panels'][s]['methods'][role]['hit']==n)
                print(role,n,end=' ')
            cnt=Counter(zip(panels[s,'base'],panels[s,'final']))
            p=report['panels'][s]['pairs']['final-base']
            check(cnt[False,True]==p['gained'] and cnt[True,False]==p['lost'])
            print('gained',p['gained'],'lost',p['lost'])
        print('VERIFIED',len(heard),'flights',len(hashes),'members')
if __name__=='__main__':verify(sys.argv[1])
