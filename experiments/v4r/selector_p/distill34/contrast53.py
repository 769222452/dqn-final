"""Assess only the three training-only programs in LATE53_ZH after exact replay."""
from bench import *
import checkactor39 as probe, evaluate34 as ev, freeze53, population, reflight39

PARENTS=('physical','prior768','late768','late864')
PAIRS=(('physical','prior768'),('physical','late768'),('prior768','late768'),('physical','late864'))
REJECT={'CERTIFICATION_REJECTED','EXECUTION_REJECTED'}

def decode_line(r,baseline,refs,g):
    arm=r['arm']
    if arm=='I':
        z=baseline
    else:
        origin=reflight39.source_for(arm,g)
        z=refs[origin][r['seed']+'_B']['trials'][arm]
        check(z and z['status'] in ('UNCHANGED','MEASURED'),'not directly measured')
    check(z['hit']==int(r['J']) and int(r['I'])==baseline['hit'] and
          ((not r['adv'] and z['G']==baseline['G']) or float(r['adv'])==z['G']-baseline['G']),'incorrect return')
    return dict(arm=arm,tick=int(r['time']) if r['time'] else 0,hit=z['hit'],G=z['G'],
                violation=z['violation'],end=z['time'],reason=z['reason'],d=z['d'],v=z['v'])

def compare(z,old,new):
    a,b=z[old],z[new]
    change=(b['arm']!=a['arm'])
    if not change:
        check(a==b,'same program had different outcomes')
    return dict(group=z['group'],seed=z['seed'],tile=z['tile'],I=z['I'],T=z['T'],before=old,after=new,
                original_arm=a['arm'],selected_arm=b['arm'],changed=int(change),
                baseline=a['hit'],additional=b['hit'],won=int(a['hit']<b['hit']),lost=int(a['hit']>b['hit']),
                loss_I=int(b['hit']<z['I']),missed_T=int(b['hit']<z['T']),gap_T=int(z['I']==0 and z['T']==1 and b['hit']==0),
                helped_T=int(z['I']==0 and z['T']==1 and b['hit']>a['hit']),
                new_neither=int(z['I']==0 and z['T']==0 and b['hit']>a['hit']),
                gain=b['G']-a['G'],new_unsafe=int(b['violation']>a['violation']),
                new_early=int(b['end']<1200<=a['end']),new_reject=int(b['reason'] in REJECT and a['reason'] not in REJECT))

def summarize(z):
    check(len(z)==len({q['seed'] for q in z})>0,'duplicate')
    totals={k:sum(r[k] for r in z)for k in ('I','T','changed','baseline','additional','won','lost','loss_I',
        'missed_T','gap_T','helped_T','new_neither','new_unsafe','new_early','new_reject')}
    check(totals['additional']-totals['baseline']==totals['won']-totals['lost'],'unpaired')
    return dict(n=len(z),**totals,mean_return_difference=math.fsum(r['gain'] for r in z)/len(z))

def verify(z):
    p=z['physical']
    for k in ('late768','late864','prior768'):
        t=864 if k=='late864' else 768
        q=z[k]
        if (p['arm']!='I' and p['tick']<=t) or (q['arm']!='I' and q['tick']<t):
            check(q==p,'invalid divergence')
        if p['arm']!=q['arm']:
            check(q['tick']>=t and (p['arm']=='I' or q['tick']<p['tick']),'priority violation')

def run():
    freeze53.check_pair()
    ids={}
    allrows=[]
    for g in population.LEARN:
        refs={}
        exports={}
        for name in PARENTS:
            f=D/'reports'/('check_'+name)
            payload=ev.artifact(name)
            proof=read(f/(g+'.json'))
            check(proof['file']==digest(payload) and proof['entry']==sha(Path(probe.__file__).read_bytes()),'training verification')
            for k,u in proof['panels'].items():
                if k not in refs:
                    uid,refs[k]=verified(k)
                    ids[k]=uid
                check(ids[k]==u==payload['training'][k],'branch changed')
            data=readt(f/(g+'.csv'))
            check([x['seed'] for x in data]==[x['seed'] for x in population.cases(g)],'denominator')
            check(proof['counts']=={k:sum(int(x[k])for x in data)for k in proof['counts']},'counts')
            exports[name]={x['seed']:x for x in data}
        for x in population.cases(g):
            s=x['seed'];base=refs[g][s+'_I']
            d={n:decode_line(exports[n][s],base,refs,g)for n in PARENTS}
            d.update(seed=s,tile=x['tile'],group=g,I=base['hit'],T=refs[g][s+'_T']['hit'])
            verify(d)
            allrows.append(d)
    check(len(allrows)==868,'training panel')
    out=D/'reports/contrast53'
    pairs=[];brief=[]
    for a,b in PAIRS:
        r=[compare(z,a,b)for z in allrows]
        pairs+=r
        for g in ('combined',*population.LEARN):
            subset=[z for z in r if z['group']==g or g=='combined']
            stats=summarize(subset)
            brief.append(dict(before=a,after=b,group=g,**stats))
            if g=='combined':print(a,b,stats)
    table(out/'pairs.csv',pairs)
    table(out/'comparison.csv',brief)
    save(out/'receipt.json',dict(sources=ids,actors={k:digest(ev.artifact(k))for k in PARENTS},
        files={x:sha((out/x).read_bytes()) for x in ('pairs.csv','comparison.csv')},
        code=sha(Path(__file__).read_bytes()),scope='exploratory exact replay, not new cases'))

if __name__=='__main__':run()
