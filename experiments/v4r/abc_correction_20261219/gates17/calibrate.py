"""Read only Early17 fit-panel records and emit the precommitted controller heads."""
from .policy import *
def main():
    root=old.ROOT
    z=load(root/'frozen.json')
    check(z['sha256']=='ef18b9b1deb04068a2d5aada05bcfbd880be8a3f5a0fa674981e8c811d42d880' and
          z['sha256']==digest({k:v for k,v in z.items()if k!='sha256'}),'frozen')
    fit=ids('fit')
    d=dict(legacy=z['rule'],risk={},fit=fit,parent=PARENT,early=z['sha256'],receipts={})
    for m in ('base','a04'):
        rec=load(root/'receipts'/('baseline.json'if m=='base'else'actions.json'))
        check(rec['protocol']==z['run']and [r['seed']for r in rec['records'][m]]==fit,'fit coverage')
        data=[]
        for k,r in zip(fit,rec['records'][m]):
            path=root/'flights'/m/f'{k}.json.gz';a=load(path)
            check(file_sha256(path)==r['sha256'] and a['case']==CASES[k] and a['role']==m and a['key']==rec['protocol']
                    and a['digest']==digest(a['data'])and not a['data']['row']['failed'],'training record')
            data.append(a['data'])
        d['receipts'][m]=[r['sha256']for r in rec['records'][m]]
        heads=d['risk'][m]={}
        for t in DENSE:
            q=[r for r in data if r['trace'][t//48][1][17:19]==[0.,1.]]
            X=np.stack([features(*r['trace'][t//48]) for r in q])
            Y=np.array([[r['row']['dD_km'],r['row']['dV_mps']] for r in q])
            h=projection(X,Y);del h['pool']
            h['n']=len(q);heads[str(t)]=h
    save(SRC/'heads.json',d)
    print(digest(d),len(fit))
if __name__=='__main__':main()
