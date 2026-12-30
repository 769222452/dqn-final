"""Post-confirmation breakdowns of paired misses. Never used to choose a policy."""
from collections import Counter
import math
from pathlib import Path
from bench import D,read,readt,digest,sha,check,save,table

DEST=D/'reports/shortage68'
BASE=D/'reports'
DIRS={'short_fast':'high','fast':'high','long_fast':'high','short':'middle','center':'middle',
      'long':'middle','short_slow':'low','slow':'low','long_slow':'low'}

def verify(r):
    check(r['direction']in DIRS and len(r['pair'])==2 and r['pair']==r['I_hit']+r['T_hit'],'stratum')
    speed=float(r['target_mps'])
    check(1300<=speed<1600 and DIRS[r['direction']]==('low'if speed<1400 else 'middle'if speed<1500 else 'high'),'speed band')
    for k in 'ITJ':
        known=r[k+'_reason']in ('COMPLETED_MISS','COMPLETED_HIT')
        d,v,t=map(float,(r[k+'_d'],r[k+'_v'],r[k+'_time']))
        check(all(math.isfinite(e)for e in (d,v,t)),'invalid')
        ok=known and t==1200 and int(r[k+'_violation'])==0 and abs(d)<=5 and abs(v)<=25
        check(r[k+'_hit']in ('0','1') and int(r[k+'_hit'])==ok,'bad endpoint')
        if known:
            check(t==1200,'wrong endpoint')
            what='_'.join([w for w,b in [('short',d< -5),('long',d>5),('slow',v< -25),('fast',v>25)]if b]) or 'hit'
        else:what=r[k+'_reason']
        check(what==r[k+'_mode'],'mismatch')
    check((r['class_name']=='none_succeeded')==(r['pair']=='00' and r['J_hit']=='0'),'class')
    return r

def short(r,lower,upper):
    return r['I_reason']=='COMPLETED_MISS' and lower < -float(r['I_d']) <= upper

def pack(label,where,rows):
    check(len(rows)==len({z['seed']for z in rows}),'duplicate')
    c=Counter(x['T_hit']+x['J_hit']for x in rows)
    remain=[x for x in rows if x['J_hit']=='0']
    return dict(severity=label,band=where,n=len(rows),J=c['01']+c['11'],T=c['10']+c['11'],
        rescue_both_miss=c['01'],rescued_T_only=c['11'],missed_T_only=c['10'],still_all_missed=c['00'],
        short_J=sum(z['J_mode'].startswith('short')for z in remain),
        slow_J=sum(z['J_mode'].endswith('slow')for z in remain),
        untouched=sum(not z['physical_s'] for z in remain))

def analyze(group):
    d=BASE/('casebook59_'+group)
    proof=read(d/'receipt.json')
    check(proof['role']=='confirm' and proof['cohort']==group and
          proof['files']['cases.csv']==sha((d/'cases.csv').read_bytes()),'casebook hash')
    rows=[verify(r)for r in readt(d/'cases.csv')]
    check(len(rows)==len({r['seed']for r in rows})==proof['all_cases']['n'],'manifest')
    severity=[]
    for label,lo,hi in [('all_short',5,float('inf')),('5_to_10',5,10),('over_10',10,float('inf'))]:
        subset=[r for r in rows if short(r,lo,hi)]
        for band in ['all','high','middle','low']+list(DIRS):
            chosen=[r for r in subset if band in ('all',DIRS[r['direction']],r['direction'])]
            severity.append(pack(label,band,chosen))
    transitions=Counter((x['I_mode'],x['T_mode'],x['J_mode'],x['choice'],x['path'])
                         for x in rows if x['class_name']=='none_succeeded')
    table(DEST/(group+'_severity.csv'),severity)
    table(DEST/(group+'_residual.csv'),[dict(I=a,T=b,J=c,option=d,path=e,n=v)
          for (a,b,c,d,e),v in sorted(transitions.items())])
    return rows

def historical():
    p=BASE/'win_sets39_full'
    data=readt(p/'reconciled.csv')
    check(len(data)==len({r['seed']for r in data})==993,'history')
    missed=readt(p/'uncovered.csv')
    check({r['seed']:r for r in missed}=={r['seed']:r for r in data if r['J_hit']=='0'}
          and len({r['seed']for r in missed})==len(missed),'uncovered')
    logs={r['seed']:r for r in readt(BASE/'eval_confirm_archive/trace.csv')}
    repeats=readt(BASE/'refly_confirm_fit_wins/repeat.csv')
    fitlog={r['seed']:r for g in ('historical','rescue_fit') for r in readt(BASE/('check_timing/'+g+'.csv'))}
    check(len(repeats)==len({z['seed']for z in repeats})==166,'reflight log')
    for item in repeats:
        key=item['seed'];r=fitlog[key]
        check(key not in logs and r['arm']==item['choice'] and item['identical_branch']=='1' and
              item['independent_start']=='1' and r['J']==item['J'],'reflight mismatch')
        logs[key]=dict(choice=r['arm'],physical_s=r['physical_s'])
    out=[]
    for r in missed:
        i,t,policy=r['I_hit'],r['T_hit'],r['original']
        path=logs[r['seed']]
        check(r['J_reason']=='COMPLETED_MISS' and r['pair']==i+t,'premature or pair')
        d,v=float(r['J_d']),float(r['J_v'])
        report=dict(seed=r['seed'],origin=policy,status=r['status'],direction=r['direction'],
             current_IT=r['pair'],loss_vs_I=int(i),miss_vs_T=int(t),
             choice=path.get('choice'),first_change_s=path.get('physical_s'),
             d_km=d,v_mps=v,range_short=int(d< -5),range_long=int(d>5),
             v_low=int(v< -25),v_high=int(v>25))
        check(any(report[k]for k in ('range_short','range_long','v_low','v_high')),'no cause')
        out.append(report)
    table(DEST/'historical_gaps.csv',out)

def run():
    inputs={}
    for group in ('confirm','focus_confirm','archive'):
        rows=analyze(group)
        inputs[group]=sha((BASE/('casebook59_'+group)/'receipt.json').read_bytes())
        print(group,Counter(r['J_mode']for r in rows if r['class_name']=='none_succeeded'))
    historical()
    for path in ('win_sets39_full/reconciled.csv','win_sets39_full/uncovered.csv','eval_confirm_archive/trace.csv',
                 'refly_confirm_fit_wins/repeat.csv','check_timing/historical.csv','check_timing/rescue_fit.csv'):
        inputs[path]=sha((BASE/path).read_bytes())
    save(DEST/'receipt.json',dict(inputs=inputs,files={p.name:sha(p.read_bytes())for p in DEST.glob('*.csv')},
         scope='post hoc, conditioned on failure of I or all three methods',code=sha(Path(__file__).read_bytes())))

if __name__=='__main__':run()
