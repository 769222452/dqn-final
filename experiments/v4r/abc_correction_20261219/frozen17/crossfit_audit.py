"""Post-fit label diagnostics. No tuning, no deployment-set reads."""
import csv
from . import selector, learner, fitting
from .pilot import ROOT, check, digest, c, save


def concordance(pairs):
    # Half credit on ties. This is descriptive and observations share scenarios.
    return sum((a>b)+.5*(a==b) for a,b in pairs)/len(pairs) if pairs else None


def inspect(groups,calibration,method_list):
    rows=[]
    for g in groups:
        held=g['scene']
        others=[p for p in groups if p['scene']!=held]
        model=selector.train(fitting.examples(others))
        q=g['q']
        for method in method_list:
            logged=[t['action'] for t in g['observed']]
            top=selector.rank(model,method,q['index'],q['obs'],q['base'],logged)
            saved=next(t['top'] for t in calibration[method]['probes'] if t['scene']==held)
            check((top is None and saved is None) or
                  (top and saved and top['slot']==saved['slot'] and abs(top['value']-saved['value'])<1e-10),
                  'diagnostic calibration replay drift')
            for i,t in enumerate(g['observed']):
                delta=selector.delta(q['base'],t['action'])
                pred=learner.score(model['weights'],method,q['obs'],delta)
                score=pred['mean']-pred['std']-pred['risk']
                eligible=(q['index'] in model['clocks'] and pred['support']>=selector.GATE['min_distinct']
                          and pred['risk']<=selector.GATE['risk_cap'])
                rows.append(dict(scene=held,method=method,index=q['index'],slot=t['slot'],initial_hit=t['hit'][0],
                        hit=t['hit'][1],loss=t['hit']==[True,False],rescue=t['hit']==[False,True],
                        adv=t['G'][1]-t['G'][0],clock_supported=q['index'] in model['clocks'],
                        eligible=eligible,top=bool(top and top['slot']==i),value=score,**pred))
    return rows


def stats(rows):
    viable=[r for r in rows if r['eligible']]
    pairs=[(x['value'],y['value']) for x in viable for y in viable
           if x['scene']==y['scene'] and x['adv']>y['adv']]
    anyrescue={r['scene'] for r in rows if r['rescue']}
    possible={r['scene'] for r in viable if r['rescue']}
    best={r['scene'] for r in viable if r['rescue'] and r['top']}
    chosen={r['scene'] for r in viable if r['rescue'] and r['top'] and r['value']>0.}
    hit=[r for r in rows if r['initial_hit'] and r['support']>=2]
    riskpairs=[(x['risk'],y['risk']) for x in hit for y in hit
               if x['scene']==y['scene'] and x['loss'] and not y['loss']]
    return dict(n=len(rows),eligible=len(viable),eligible_unsafe=sum(r['loss'] for r in viable),
                known_rescuable=len(anyrescue),supported=len(possible),first_rank=len(best),
                first_and_positive=len(chosen),rank_pairs=len(pairs),concordance=concordance(pairs),
                risk_pairs=len(riskpairs),risk_concordance=concordance(riskpairs),
                positive_but_harmful=sum(r['top'] and r['value']>0 and r['loss'] for r in viable))


def main():
    policy=c.read(ROOT/'frozen.json')
    data=c.read(ROOT/'fit_labels.json')
    cal=c.read(ROOT/'calibration.json')
    check(policy['labels']==digest(data) and policy['calibration']==digest(cal),'fit packet identity')
    rows=inspect(data['groups'],cal,selector.METHODS)
    summary={k:stats([r for r in rows if r['method']==k]) for k in selector.METHODS}
    with (ROOT/'fit_predictions.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(ROOT/'fit_audit.json',dict(policy=policy['sha256'],stats=summary))
    print(summary)


if __name__=='__main__':
    main()
