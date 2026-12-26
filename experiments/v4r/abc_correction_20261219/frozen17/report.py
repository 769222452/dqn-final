"""Read sealed results only; never call the student, learner or flight engine."""
import csv
import json
from pathlib import Path
import hashlib
import sys


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(val, name):
    if not val:
        raise ValueError(name)


def load(p):
    return json.loads(p.read_bytes())


def write(p,items):
    with p.open('w',encoding='utf-8-sig',newline='') as stream:
        f=csv.DictWriter(stream,fieldnames=list(items[0]))
        f.writeheader()
        f.writerows(items)


def verify(d,primary,shadow):
    frozen=load(d/'frozen.json')
    extra=load(d/'shadow_policy.json')
    check(primary['policy']==frozen['sha256']==extra['parent'] and
          shadow['policy']==extra['sha256'] and extra['model']==frozen['model'],'changed model')
    check(frozen['source']==extra['source'] and all(sha((Path(__file__).parent/n).read_bytes())==h
          for n,h in frozen['source'].items()),'unbound source')
    check(frozen['thresholds']=={'network':None,'ridge':None,'direction':.1},'not the intended pilot')
    check(extra['thresholds']=={'network':0.,'ridge':0.,'direction':0.},'shadow threshold')
    check(len(primary['records'])==len(shadow['records'])==20,'panel size')
    fit=load(d/'fit_labels.json')
    fit_sc={g['scene'] for g in fit['groups']}
    tests=set()
    for orig,aux in zip(primary['records'],shadow['records'],strict=True):
        q=orig['task']
        seed=q['case']['scenario']['seed']
        check(q==aux['task'] and seed not in tests|fit_sc,'scene identity')
        tests.add(seed)
        base=orig['results']['base']
        check(base==aux['results']['base'] and orig['results']['network']==orig['results']['ridge']==base,
              'unexpected fallback')
        actions={}
        for rec in [orig,aux]:
            for k,r in rec['results'].items():
                iv=json.dumps(r['intervention'],sort_keys=True)
                if iv in actions:
                    check(actions[iv]==r['flight'],'identical action not reused')
                actions[iv]=r['flight']
    check(len(tests)==20 and len(fit_sc)==27,'scene count')
    check(len(fit['evidence'])==59 and all(sha((d/k).read_bytes())==v for k,v in fit['evidence'].items()),
          'incomplete physical labels')
    return frozen,fit


def paired(result,mode):
    for rec in result['records']:
        case=rec['task']['case']
        ref=rec['results']['base']['row']
        for k,res in rec['results'].items():
            r=res['row']
            iv=res['intervention']
            contrast=res.get('contrast',{})
            yield dict(phase=mode,role=rec['task']['role'],case=case['case_id'],seed=case['scenario']['seed'],
                       method=k,km=case['target']['range_km'],mps=case['target']['speed_mps'],
                       ref_hit=ref['hit'],hit=r['hit'],gain=r['hit'] and not ref['hit'],
                       loss=ref['hit'] and not r['hit'],ref_G=ref['G'],G=r['G'],delta_G=r['G']-ref['G'],
                       ref_range_error=ref['dD_km'],range_error=r['dD_km'],
                       ref_speed_error=ref['dV_mps'],speed_error=r['dV_mps'],
                       actual_change_s=None if iv is None else iv['index']*48,
                       action6=None if iv is None else json.dumps(iv['action']),
                       request_s=contrast.get('first_request_s'),execution_s=contrast.get('first_execution_s'),
                       end_s=r['t_end'],reason=r['failure_category'],violation=r['physical_violation'],
                       margin=r['min_margin'],switches=r['n_switches'],receipt=res['flight'])


def summarize(mode,result):
    for role in ('historical','development'):
        for method in ('base','network','ridge','direction'):
            t=result['totals'][role][method]
            yield dict(phase=mode,role=role,method=method,**{k:v for k,v in t.items() if k!='counts'},
                       categories=json.dumps(t['counts'],sort_keys=True))


def write_report(d):
    primary,shadow=[load(d/n) for n in ('results.json','shadow_results.json')]
    frozen,fit=verify(d,primary,shadow)
    rows=list(paired(primary,'gated'))+list(paired(shadow,'shadow'))
    summary=list(summarize('gated',primary))+list(summarize('shadow',shadow))
    write(d/'outcomes.csv',rows)
    write(d/'summary.csv',summary)
    labelrows=[]
    for g in fit['groups']:
        for t in g['observed']:
            labelrows.append(dict(seed=g['scene'],origin=g['origin'],group=g['stratum'],clock=g['q']['t'],
                                  alternative=t['slot'],ref_hit=t['hit'][0],alt_hit=t['hit'][1],
                                  advantage=t['G'][1]-t['G'][0],base=json.dumps(g['q']['base']),
                                  action6=json.dumps(t['action'])))
    write(d/'labels.csv',labelrows)
    for h in summary:
        print(h['phase'],h['role'],h['method'],h['hits'],h['interventions'],h['rescues'],h['losses'],
              round(h['mean_G'],6),round(h['range_abs'],4),round(h['speed_abs'],4),h['counts'] if 'counts' in h else h['categories'])
    print('Flights before conditional supplement',len(fit['evidence'])+primary['flights']+shadow['added'])
    print('Reused',shadow['reused'],'same alternate actions between experiments')
    if (d/'failure_results.json').exists():
        challenge=load(d/'failure_results.json')
        done={g['scene'] for g in fit['groups']}|{a['task']['case']['scenario']['seed'] for a in primary['records']}
        additional={a['task']['case']['scenario']['seed'] for a in challenge['records']}
        check(len(additional)==len(challenge['records'])==4 and not done.intersection(additional),
              'supplement overlap')
        all_rows=[]
        for rec in challenge['records']:
            ref=rec['results']['base']['row']
            check(not ref['hit'],'expected historical miss')
            for name,res in rec['results'].items():
                row=res['row']
                all_rows.append(dict(seed=rec['task']['case']['scenario']['seed'],method=name,
                    reference=ref['hit'],hit=row['hit'],G=row['G'],range_error_km=row['dD_km'],
                    speed_error_mps=row['dV_mps'],t_s=row['t_end'],intervention=json.dumps(res['intervention']),
                    reason=row['failure_category'],flight=res['flight']))
        write(d/'hard.csv',all_rows)
        print('Total distinct new flights including supplement',
              len(fit['evidence'])+primary['flights']+shadow['added']+challenge['flights'])


if __name__=='__main__':
    write_report(Path(sys.argv[1]))
