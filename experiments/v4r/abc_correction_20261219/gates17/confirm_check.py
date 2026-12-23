"""Reload all independent records, recompute the routing and verify the observed execution."""
from .confirm import CO,TEST,branch,source
from .stats import *
D=ROOT.parent/'confirm'/'output'
CONF='7ad3c2a82fc66ac48dea162a671a5f59ad22725e2065ffab9aba2f27d187f732'
CJ='39777844'

def inspect_case(t):
    k,rr=t
    CASES[k]=CO[k]
    try:
        data={}
        for arm,r in rr.items():
            file=D/'flights'/arm/f'{k}.json.gz';h=file_sha256(file)
            z=load(file);d=z['data'];mode=z['mode']
            check(z['key']==CONF and z['case']==CO[k]and z['arm']==arm and z['digest']==digest(d)
                and r==dict(arm=arm,mode=mode,**summary(k,d,h)),'record')
            validate(d,frozen(),mode,k)
            data[arm]=d
            if arm=='route':
                start=z['pre']
                check(branch(start)==mode and mode in ('guard','w2'),'routing')
                if mode=='guard':
                    check(d['gate']['lift'][4]==.5 and d['gate']['guard']==start[:2],'guard')
            else:check(mode==arm,'bad role')
        first=data['zero']['trace'][0][1:]
        if start is not None:check(first==start[:2],'pre-action disagreement')
        check((rr['route']['mode']=='guard')==('w2'in data),'missing comparison')
        check(all(s['gate']['lift'][-1]==data['zero']['gate']['lift'][-1]for s in data.values()),'truth')
        if 'w2' in data:check(data['w2']['trace'][0][1:]==first,'start')
        actual=list(data)
        data['guard']=data['route'] if 'w2'in data else data['zero']
        data.setdefault('w2',data['route'])
        buf=[]
        for name,d in data.items():
            r=d['row'];x=data['zero']['row']
            buf.append(dict(k=k,arm=name,mode=rr['route']['mode'],storage=name if name in actual else
                ('route' if name=='w2' or 'w2'in actual else 'zero'),
                S=r['target_range_km'],V=r['target_speed_mps'],hit=int(r['hit']),G=r['G'],category=r['failure_category'],
                failed=int(r['failed']),physical=int(r['physical_violation']),dd=r['dD_km'],dv=r['dV_mps'],
                duration=r['t_end'],margin=r['min_margin'],switches=r['n_switches'],seconds=r['wall_s'],
                predictedD=start[2][0]if start else '',predictedV=start[2][1]if start else '',
                initial=d['gate']['lift'][0],taken=d['gate']['lift'][2],prior=int(x['hit']),
                **compare(data['zero'],d)))
        return buf
    finally:del CASES[k]

def main():
    q=load(D/'protocol.json');rec=load(D/'receipts/confirm.json');end=load(D/'complete.json');cc=D/'cloud'
    check(digest(q)==CONF==rec['protocol']==end['protocol'] and q['files']==source() and q['design']==TEST and
          q['prior']['files']==code() and q['cases']==digest(list(CO.values()))and load(D/'cohorts.json')==list(CO.values()),'protocol')
    check(q['revision'].startswith('78b2f57') and (cc/'revision.txt').read_text().strip()==q['revision']and
          load(cc/'preflight_confirm.json')==q and (cc/'exit').read_text().strip()=='0' and
          (cc/'accounting.txt').read_text().startswith(CJ+'|COMPLETED|96|') and (cc/f'slurm-{CJ}.out').read_text().strip().endswith('VERIFIED_CONFIRM17'),'account')
    for h in ('confirm','final'):
        sha,f=(D/'transfer'/f'{h}.sha256').read_text().split()
        check(file_sha256(D.parent/f)==sha,'download')
    check(load(D/'queues/confirm.json')==[[m,k]for k in CO for m in ('zero','route')],'queue')
    check(end['job']==CJ and not end['accessed_test']and end['workers']==96 and len(load(D/f'allocation_{CJ}.json')['affinity'])>=96,'allocation')
    groups={m:{r['seed']:r for r in a}for m,a in rec['records'].items()}
    check(sum(map(len,groups.values()))==sum(map(len,rec['records'].values()))==end['flights']==len(list((D/'flights').glob('*/*.json.gz'))),'inventory')
    check(set(CO)==set(groups['route'])==set(groups['zero'])and set(groups['w2'])<=set(CO),'coverage')
    with ProcessPoolExecutor(max_workers=4)as pool:
        a=[r for bunch in pool.map(inspect_case,[(k,{m:q[k]for m,q in groups.items()if k in q})for k in CO],chunksize=5)for r in bunch]
    table('confirm_cases.csv',a)
    print('VERIFIED',end)
    rows=[]
    for m in ['zero','w2','guard','route']:
        b=[r for r in a if r['arm']==m]
        check([r['k']for r in b]==list(CO),'denominator')
        good,lost,net=count([v['hit']-v['prior']for v in b])
        lo,hi=interval([100*(v['hit']-v['prior'])for v in b],True)
        x=[v for v in b if not v['failed']]
        fail=Counter(v['category']for v in b if v['failed'])
        rows.append(dict(mode=m,hits=sum(v['hit']for v in b),N=len(b),rescued=good,lost=lost,net=net,
              pct=100*mean(v['hit']for v in b),lo=lo,hi=hi,G=mean(v['G']for v in b),
              misses=sum(not v['hit']for v in x),failed=len(b)-len(x),physical=sum(v['physical']for v in b),
              abs_dd=mean(abs(v['dd'])for v in x),abs_dv=mean(abs(v['dv'])for v in x),switches=mean(v['switches']for v in b),
              both=sum(b[i]['hit']and b[i+1]['hit']for i in range(0,len(b),2)),cases_guard=sum(v['mode']=='guard'for v in b)))
        print(rows[-1],fail)
        print('UNSUCCESSFUL',[(v['k'],round(v['dd'],2),round(v['dv'],2),v['mode'])for v in b if not v['hit']])
    table('confirm_summary.csv',rows)
if __name__=='__main__':main()
