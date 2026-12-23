"""Check the interpretation of prospective switching risk using archived paired anchors only."""
from .audit import *
from statistics import mean,median
def reference(panel,role):
    name=role if role=='base' or panel=='fit' else 'constant'
    rec=load(old.ROOT/'receipts'/((('baseline'if name=='base'else'actions')if panel=='fit'else'dev')+'.json'))
    check(rec['protocol']==load(old.ROOT/'frozen.json')['run'],'old run')
    for r in rec['records'][name]:
        k=r['seed']
        file=old.ROOT/'flights'/name/f'{k}.json.gz'
        z=load(file)
        check(file_sha256(file)==r['sha256'] and z['case']==CASES[k] and z['key']==rec['protocol'] and digest(z['data'])==z['digest'],'old data')
        yield k,z['data']
def calculate():
    out=[]
    for p in ('fit','dev'):
        for (k,a),(j,b) in zip(reference(p,'base'),reference(p,'a04'),strict=True):
            check(k==j,'pair')
            for i,t in enumerate(DENSE):
                if not all(i<len(s['trace'])for s in (a,b)):break
                u,v=a['trace'][i],b['trace'][i]
                check(u[0]==v[0]==t,'clock')
                if any(r[1][17:19]!=[0.,1.]for r in (u,v)):continue
                x,y=a['row'],b['row']
                A,B=[forecast(model()['risk'][name][str(t)],*z)for name,z in [('base',u),('a04',v)]]
                prefix=(u==v and a['steps'][:16*i]==b['steps'][:16*i] and a['execution'][:16*i]==b['execution'][:16*i]
                         and a['plans'][:i]==b['plans'][:i] and a['requests'][:4*i]==b['requests'][:4*i])
                choose=next_state('dense',*u,None)[0] if prefix else None
                out.append(dict(panel=p,k=k,t=t,common=prefix,clock7=t in SEVEN,choose=choose,
                    offerrD=abs(A[0]-x['dD_km']),offerrV=abs(A[1]-x['dV_mps']),
                    onerrD=abs(B[0]-y['dD_km']),onerrV=abs(B[1]-y['dV_mps']),
                    A=x['hit'],B=y['hit'],gain=y['G']-x['G'],offD=A[0],offV=A[1],onD=B[0],onV=B[1],
                    done=not (x['failed'] or y['failed'])))
    table('forecast_rows.csv',out)
    stats=[]
    for p in ['fit','dev']:
        for t in DENSE:
            q=[r for r in out if r['panel']==p and r['t']==t and r['done']]
            common=[r for r in q if r['common']]
            stats.append(dict(panel=p,t=t,total=len(q),common=len(common),seven=t in SEVEN,
                off_MAE_D=mean(r['offerrD']for r in q),off_MAE_V=mean(r['offerrV']for r in q),
                on_MAE_D=mean(r['onerrD']for r in q),on_MAE_V=mean(r['onerrV']for r in q),
                only_on=sum(r['B'] and not r['A']for r in common),only_off=sum(r['A'] and not r['B']for r in common),
                chosen_on=sum(r['choose']for r in common),captured=sum(r['B']and not r['A']and r['choose']for r in common),
                missed=sum(r['B'] and not r['A']and not r['choose']for r in common),
                harmed=sum(r['A']and not r['B']and r['choose']for r in common)))
    table('forecast_by_time.csv',stats)
    for s in stats:
        if s['panel']=='dev' and s['t'] in (0,48,96,144,192,384,528,912,1152):print(*s.values())
if __name__=='__main__':calculate()
