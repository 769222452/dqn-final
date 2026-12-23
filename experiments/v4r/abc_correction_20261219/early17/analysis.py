"""Analysis only, never imported by training or flight execution."""
from .audit import *
from .search import NAMES
from statistics import mean
from math import comb
from collections import defaultdict
old_root=Path(os.environ['RELAY17_ROOT'])/'fixed'
def previous():
    key='ecd22a740180d55ad467c73af1d761041056f3278ea62432f9e437811078c13b'
    frozen=load(old_root/'frozen.json')
    check(frozen.pop('sha256')==digest(frozen)==key,'wrong historical comparison')
    s=load(old_root/'policies/final.json')
    check(s['rule']==frozen['rule'],'historical strategy')
    hist=[]
    for tag in ['fit','hold','dev']:
        rec=load(old_root/'receipts'/f'{tag}.json')['records']['final']
        check([x['seed']for x in rec]==ids(tag),'archive membership')
        for q in rec:
            k=q['seed'];file=old_root/'flights/final'/f'{k}.json.gz';d=load(file)
            check(d['case']==CASES[k]and d['model']==digest(s)and d['digest']==digest(d['data']) and
                  file_sha256(file)==q['sha256'],'history drift')
            x=d['data']['row']
            c.validate_outcome(x,cfg=c.CFG)
            audit.outcome(d['data'],CASES[k]['target'])
            hist.append(dict(k=k,split=tag,role='previous',hit=x['hit'],G=x['G'],dD=x['dD_km'],dV=x['dV_mps'],
                      failed=x['failed'],physical=x['physical_violation'],category=x['failure_category'],
                      switches=x['n_switches'],seconds=x['wall_s'],min_margin=x['min_margin'],policy=key,ref_sha=q['sha256']))
    check([sum(q['hit']for q in hist if q['split']==s) for s in ['fit','hold','dev']]==[105,37,107],'old results')
    table('previous.csv',hist)
def count(a):
    finished=[r for r in a if not r['failed']]
    errors=[[abs(r['dD'])>5,abs(r['dV'])>25]for r in finished if not r['hit']]
    return dict(n=len(a),hits=sum(r['hit']for r in a),pct=100*mean(int(r['hit'])for r in a),
       G=mean(r['G']for r in a),dD=mean(abs(r['dD'])for r in finished) if finished else None,
       dV=mean(abs(r['dV'])for r in finished)if finished else None,
       fail=len(a)-len(finished),violations=sum(r['physical']for r in a),categories=dict(Counter(r['category']for r in a)),
       D_only=errors.count([True,False]),V_only=errors.count([False,True]),both=errors.count([True,True]),
       switches=mean(r['switches']for r in a),seconds=mean(r['seconds']for r in a),margin=min(r['min_margin']for r in a))
def compare(b,a,split):
    check([r['k']for r in b]==[r['k']for r in a]==ids(split),'unpaired')
    plus=[r['k']for w,r in zip(b,a)if not w['hit']and r['hit']]
    minus=[r['k']for w,r in zip(b,a)if w['hit']and not r['hit']]
    n=len(plus)+len(minus)
    m=2 if split=='repeat'else 1
    diff=np.array([[100*(int(r['hit'])-int(w['hit'])),r['G']-w['G']]for w,r in zip(b,a)])
    diff=diff.reshape(-1,m,2).mean(axis=1)
    idx=np.random.default_rng(170000+len(b)+m).integers(0,len(diff),(20000,len(diff)))
    lo,hi=np.quantile(diff[idx].mean(1),[.025,.975],axis=0)
    return dict(plus=plus,minus=minus,pp=diff[:,0].mean().item(),dG=diff[:,1].mean().item(),
                ci_pp=[float(lo[0]),float(hi[0])],ci_G=[float(lo[1]),float(hi[1])],
                exact_p=None if m==2 else min(1.,2*sum(comb(n,i) for i in range(min(len(plus),len(minus))+1))/2**n))
def group(tag):
    if tag=='fit':
        selection=load(ROOT/'selection.json')
        base=rows('baseline')
        controls=[r for r in rows('actions') if r['role']==selection['constant']]if selection['constant']!='base'else base
        roles=dict(base=base,constant=controls,final=rows('fit'))
    else:
        allrows=rows(tag)
        roles={m:[r for r in allrows if r['role']==m]for m in ('base','constant','final')}
    if tag!='repeat':roles['previous']=[r for r in rows('previous')if r['split']==tag]
    return roles
def training():
    base=rows('baseline');cases={r['k']:[r]for r in base}
    actions=rows('actions');grouped=defaultdict(list)
    for a in actions:
        grouped[a['role']].append(a)
        cases[a['k']].append(a)
    timing=[];selection=load(ROOT/'selection.json')
    for m in ACTIONS:
        t,n=ACTIONS[m];q=grouped[m]
        check(len(q)==120 and all(r['start']==t and r['duration']==n for r in q),'schedule')
        z=compare(base,q,'fit');s=count(q)
        check(s['hits']==selection['fixed'][m]['hits'],'outcome')
        timing.append(dict(name=m,start=t,duration=n,hits=s['hits'],G=s['G'],rescued=len(z['plus']),
                           losses=len(z['minus']),shape=sum(r['n_shape']>0 for r in q),path=sum(r['n_state']>0 for r in q),
                           failures=s['fail'],violations=s['violations']))
    table('windows.csv',timing)
    attainable=[]
    for k,allcases in cases.items():
        basecase=allcases[0]
        check([i['role']for i in allcases]==NAMES,'label coverage')
        succeeded=[i for i in allcases if i['hit']]
        start=[i['start']for i in succeeded if i['role']!='base']
        attainable.append(dict(k=k,base=basecase['hit'],base_dD=basecase['dD'],base_dV=basecase['dV'],
            unique=len(set(i['path']for i in allcases)),found=bool(succeeded),successes=len(succeeded),
            early=any(t<=192 for t in start),later=any(t>192 for t in start),schedules=' '.join(r['role']for r in succeeded)))
    table('fit_coverage.csv',attainable)
    oof=[dict(index=i,**z['setting'],hits=z['hits'],gain=z['rescued'],loss=z['loss'],G=z['G'],
          adopted=i==selection['chosen']) for i,z in enumerate(selection['cv'])]
    table('training_cv.csv',oof)
    hard=[r for r in attainable if not r['base']]
    severe=[r for r in hard if r['base_dD'] < -10]
    return dict(unique=sum(i['unique']for i in attainable),miss=len(hard),any=sum(i['found']for i in hard),
        early=sum(i['early']for i in hard),only_early=sum(i['early']and not i['later'] for i in hard),
        severe=len(severe),early_severe=sum(i['early']for i in severe),cv=oof[selection['chosen']],
        positive=sum(r['gain']>0 for r in actions),negative=sum(r['gain']<0 for r in actions),
        zero=sum(r['gain']==0 for r in actions),forced=count(actions))
def main():
    previous()
    out=dict(training=training(),panels={})
    misses=[];decisions=[];repeat=[]
    for tag in ('fit','hold','dev','repeat'):
        roles=group(tag);a=roles['final']
        x=out['panels'][tag]=dict(stats={m:count(q)for m,q in roles.items()},
            pairs={m:compare(q,a,tag)for m,q in roles.items()if m!='final'},
            interventions=sum(r['applied']for r in a),changed=sum(r['n_shape']>0 for r in a),
            start=dict(Counter(str(int(r['start']))for r in a if r['applied'])),
            durations=dict(Counter(str(r['duration'])for r in a if r['applied'])))
        for j,r in enumerate(a):
            if not r['hit']:misses.append(r)
            decisions.append(dict(split=tag,k=r['k'],S=r['targetD'],V=r['targetV'],onset=r['start'],duration=r['duration'],
                          first_change=r['first_shape'],first_motion=r['first_state'],**{m:q[j]['hit']for m,q in roles.items()},
                          G=r['G'],dD=r['dD'],dV=r['dV'],category=r['category']))
        if tag=='repeat':
            for j in range(0,120,2):
                check(a[j]['targetD']==a[j+1]['targetD'] and a[j]['targetV']==a[j+1]['targetV'],'replicate target')
                repeat.append(dict(first=a[j]['k'],second=a[j+1]['k'],S=a[j]['targetD'],V=a[j]['targetV'],
                    **{m:int(v[j]['hit'])+int(v[j+1]['hit']) for m,v in roles.items()}))
            x['repeat_both']={m:sum(r[m]==2 for r in repeat)for m in roles}
            x['repeat_one']={m:sum(r[m]==1 for r in repeat)for m in roles}
        print(tag,{m:v['hits']for m,v in x['stats'].items()},x['start'],x['durations'],flush=True)
    def better(g):
        v=out['panels'][g]['stats']
        return all(v['final'][key]>v['base'][key]for key in ('hits','G')) and all(v['final'][key]<=v['base'][key]for key in ('fail','violations'))
    out['accept']=better('hold')and better('dev')
    out['goal']=out['panels']['dev']['stats']['final']['hits']>=115
    if misses:table('misses.csv',misses)
    table('decisions.csv',decisions);table('repeat_targets.csv',repeat)
    save(R/'results.json',out)
    print(out['training'],out['accept'],out['goal'])
if __name__=='__main__': main()
