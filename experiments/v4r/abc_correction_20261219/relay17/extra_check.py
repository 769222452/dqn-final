"""Local baseline for exact prefix checks; report numerical differences to Linux separately."""
from .extra import *
if __name__=='__main__':
    p=pc.verify_policy(load(cloud.OUT/'policies/final.json'),cfg=c.CFG)
    rule=dict(mode='base')
    f=EX/'local_base.json.gz'
    if not f.exists():
        d=run_flight(p,rule,K)
        validate(d,p,rule,K)
        save(f,dict(case=CASES[K],backbone=PARENT,data=d,digest=digest(d),rule=rule))
    a=load(f)['data']
    validate(a,p,rule,K)
    out=[]
    for name,b in EXTRA.items():
        z=load(EX/(name+'.json.gz'));d=z['data']
        check(z['digest']==digest(d) and z['case']==CASES[K] and z['rule']==b and z['backbone']==PARENT and
              z['protocol']==file_sha256(EX/'design.json'),'identity')
        validate(d,p,b,K)
        out.append(row(K,name,d,a))
    table('111追加诊断.csv',out)
    def gap(l,r):
        def state(v):return np.asarray([x[2:6]for x in v['steps']])
        return dict(max_abs=np.abs(state(l)-state(r)).max(axis=0).tolist(),same_execution=l['execution']==r['execution'],
            hit_equal=l['row']['hit']==r['row']['hit'])
    comp=gap(a,get('base',K));print('compared with Linux',comp)
    if (ROOT/'flights/d16'/f'{K}.json.gz').exists():comp['d16']=gap(load(EX/'x00.json.gz')['data'],get('d16',K))
    put(R/'111跨平台核对.json',c.encode(comp))
    print('Windows exact prefixes, attempts',len(out),'hits',sum(x['hit'] for x in out))
