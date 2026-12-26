"""Retrospective finite-slate diagnostic. Never run as an online controller.

The intervention time and slates were selected for the original pilot, in
part with hindsight. Hold one complete scenario out of the *probe* fit.
Do not pool rounds, use on-policy flights as iid data or optimize hyperparameters.
"""
import json
import sys
from pathlib import Path
import numpy as np
from .diagnose import read, write

METHODS = ("unchanged", "direction_mean", "ridge", "hindsight")
EPS = 1.e-10
SCALES = np.array([.06, .2])
PENALTY = 1.
MIN_SUPPORT = 2


def encode(s, t):
    """Use actual, clipped plan displacements, including partially clipped dimensions."""
    a = np.array(t['action6'], float) - np.array(s['decision']['base'], float)
    active = np.flatnonzero(abs(a) > EPS)
    if not len(active) or len(set(active % 3)) != 1 or not np.all(np.isfinite(a)):
        raise ValueError("not a measured single-phase action")
    phase = active[0] % 3
    v = a[[phase, phase+3]] / SCALES
    v[abs(v)<EPS] = 0
    if np.max(abs(v)) > 1 + EPS:
        raise ValueError("outside logged step")
    return tuple(int(x) for x in np.sign(v)), v


def validate(samples):
    seen = set()
    for s in samples:
        q = s['decision']
        seed = s['case']['scenario']['seed']
        if (s['case']['split']!='fit' or seed in seen or q['index']!=s['index']
                or len(q['obs'])!=30 or not np.isfinite(q['obs']).all() or not s['trials']):
            raise ValueError("invalid or repeated scenario")
        seen.add(seed)
        ids = set()
        actions = set()
        for t in s['trials']:
            if (t['trial'] in ids or tuple(t['action6']) in actions or not t['full']
                    or seed!=t['seed'] or t['case_id']!=s['case']['case_id']
                    or t['hit'][0]!=s['ref'] or t['G'][0]!=s['trials'][0]['G'][0]
                    or not np.isfinite(t['G']).all()):
                raise ValueError("unpaired trial")
            encode(s,t)
            ids.add(t['trial'])
            actions.add(tuple(t['action6']))


def reward(t):
    return t['G'][1] - t['G'][0]


def options(s):
    # No outcome, sampling category, identity or terminal data in the query.
    return {'obs': s['decision']['obs'],
            'choices': [(t['trial'], *encode(s,t)) for t in s['trials']]}


def fit_scores(train, query):
    """Two diagnostics on the same support. Equal total regression weight per scene.
    Match initial vs correction head, pooling phase and actual sign across stages.
    """
    obs = np.array([s['decision']['obs'] for s in train],float)
    if not len(obs):
        return {'direction_mean':{}, 'ridge':{}}, {}
    mean, sd = obs.mean(0), obs.std(0)
    use = sd > 1.e-8

    def design(o,v):
        z = (np.asarray(o)[use] - mean[use]) / sd[use]
        z = np.clip(z,-3,3) / np.sqrt(max(1,len(z)))
        a,b = v
        vec = np.array([a,b,abs(a),abs(b),a*b])
        # Zero output for a null intervention. No free intercept or task id.
        return np.kron(vec, np.r_[1.,z])

    rows, y, support = [], [], {}
    for i,s in enumerate(train):
        factor = 1 / np.sqrt(len(s['trials']))
        for t in s['trials']:
            key,v = encode(s,t)
            support.setdefault(key,{}).setdefault(i,[]).append(reward(t))
            rows.append(factor*design(s['decision']['obs'],v))
            y.append(factor*reward(t))
    X = np.asarray(rows)
    theta = X.T @ np.linalg.solve(X@X.T + PENALTY*np.eye(len(y)), y)
    scores = {'direction_mean':{}, 'ridge':{}}
    counts = {}
    for k,key,v in query['choices']:
        groups = support.get(key,{})
        counts[k] = len(groups)
        if len(groups) >= MIN_SUPPORT:
            scores['direction_mean'][k] = float(np.mean([np.mean(g) for g in groups.values()]))
            scores['ridge'][k] = float(design(query['obs'], v)@theta)
    return scores, counts


def choose(scores):
    positive = [k for k,v in scores.items() if v>EPS]
    return min(positive, key=lambda k:(-scores[k], k)) if positive else None


def evaluate(samples, n):
    validate(samples)
    for s in samples:
        seed = s['case']['scenario']['seed']
        start = s['index']==0
        fit = [p for p in samples if p['case']['scenario']['seed']!=seed and (p['index']==0)==start]
        scores, counts = fit_scores(fit, options(s))
        trials = {t['trial']:t for t in s['trials']}
        scores.update(unchanged={}, hindsight={k:reward(t) for k,t in trials.items()})
        for method in METHODS:
            i = choose(scores[method])
            t = trials.get(i)
            ref = s['ref']
            hit = t['hit'][1] if t else ref
            first = t['action'][1] if t else None
            yield dict(round=n, case=s['case']['case_id'], head='plan' if start else 'correction',
                       clock=s['decision']['t'], method=method, training_scenarios=len(fit),
                       retrospective_group=s['group'],
                       available=len(trials), supported=sum(c>=MIN_SUPPORT for c in counts.values()),
                       rescuable=any(x['hit']==[False, True] for x in trials.values()),
                       supported_rescue=any(x['hit']==[False, True] and counts[k]>=MIN_SUPPORT
                                            for k,x in trials.items()),
                       trial=i, support=counts.get(i), score=scores[method].get(i),
                       baseline_hit=ref, hit=hit, rescue=int(hit and not ref), loss=int(ref and not hit),
                       actual_gain=reward(t) if t else 0.,
                       first_request_delay=None if first is None else first - s['decision']['t'])


def summarize(rows):
    y = np.array([r['actual_gain'] for r in rows])
    return dict(n=len(rows), eligible=sum(bool(r['supported']) for r in rows),
                supported_rescue=sum(r['supported_rescue'] for r in rows),
                switches=sum(r['trial'] is not None for r in rows),
                positive=int((y>0).sum()), negative=int((y<0).sum()), zero_incl_hold=int((y==0).sum()),
                mean_delta_G=float(y.mean()), hits=sum(r['hit'] for r in rows),
                rescue=sum(r['rescue'] for r in rows), loss=sum(r['loss'] for r in rows))


def uniform(samples):
    """Exact finite slate randomization reference. Conditioned on logged times and options."""
    pmf = np.array([1.])
    expected = 0.
    lost = 0.
    for s in samples:
        options = s['trials']
        p = sum(t['hit']==[False,True] for t in options)/len(options)
        pmf = np.convolve(pmf, [1.-p, p])
        lost += sum(t['hit']==[True,False] for t in options)/len(options)
        expected += sum(map(reward,options))/len(options)
    return dict(expected_rescues=float(pmf@np.arange(len(pmf))),expected_losses=lost,
                mean_delta_G=expected/len(samples),pmf_rescues=pmf.tolist())


def main(src,dest):
    rounds = read(src/'audit_576.json.gz')['rounds']
    rows = [x for j,r in enumerate(rounds,1) for x in evaluate(r['samples'],j)]
    summaries = {}
    for method in METHODS:
        a = [r for r in rows if r['method']==method]
        summaries[method] = {str(i):summarize([r for r in a if i=='all' or r['round']==i])
                             for i in ('all',1,2,3)}
        print(method, summaries[method]['all'])
    dest.mkdir(exist_ok=True,parents=True)
    write(dest/'heldout.csv',rows)
    reference=uniform([s for r in rounds for s in r['samples']])
    data=dict(kind='exploratory fixed-slate only', minimum_support=MIN_SUPPORT, ridge_penalty=PENALTY,
              scales=SCALES.tolist(), round_results=summaries, random_alternative=reference)
    print("Uniform among measured actions",reference['expected_rescues'],
          reference['mean_delta_G'],"P(at least 8 rescues)",sum(reference['pmf_rescues'][8:]))
    (dest/'heldout.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    main(*(Path(v) for v in sys.argv[1:]))
