"""Freeze all timing variants trained on H+R, before reading the F intervention outcomes.

The F student and teacher counts and HR labels were already seen. This analysis
is still inside training. Scoring is against measured F alternatives and cannot
substitute for a new from-zero development or confirmation comparison.
"""
from bench import *
import argparse
import timed39 as tm
import transfer39 as prior
import population, evaluate34 as ev, select35, return37 as kernel
from itertools import product

ROOT=D/'reports/transfer44'
ART=ROOT/'before_fresh.json.gz'
HR=['historical','rescue_fit']
F='fresh_fit'

def fingerprint():
    return dict(code=ev.codebook(tm.SOURCES),source=sha(Path(__file__).read_bytes()),
                plan=sha((population.BASE/'index.json').read_bytes()),binding=buildid())

def heads(raw):
    return {'inc':raw,'removed':prior.disable_outcome_auxiliary(raw)}

def freeze():
    check(not ART.exists(),'already saved')
    check(not any((D/'runs'/k).exists()for k in population.DEVELOP+population.TEST),'validation started')
    check(not (D/'runs/clock_fresh_fit/seal.json').exists(),'already measured F timing')
    spec,rows,ids=tm.data(HR)
    check(len(rows)==460 and all(r['group']!='energy_fresh_fit'for r in rows),'fit scope')
    h=tm.bridge.cv.fit(rows)
    rules={}
    for key,hh in heads(h).items():
        base={r['seed']:tm.bridge.offline(hh,r,'increment')for r in rows}
        for mode in tm.MODES:
            cut,trace=tm.rule(rows,mode)
            later={r['seed']:tm.offline(r,base[r['seed']],cut)for r in rows}
            opts,detail=tm.pre.fit_rules(rows,later)
            rules[key+'_'+mode]=dict(cut=cut,calibration=trace,early=opts['protect'],audit=detail['protect'])
    m=dict(signature=fingerprint(),groups=HR,ids=ids,coefficients=kernel.encode_heads(h),rules=rules,
           spec=digest(spec),notes='F anchors seen, F arm collection in progress, no review of those outcomes.')
    raw=enc(m)
    atom(ART,gzip.compress(raw,compresslevel=4,mtime=0))
    save(ROOT/'identity.json',dict(model=sha(raw),file=sha(ART.read_bytes()),signature=fingerprint(),
         grouped=rules,scope='diagnostic on new training tasks, no refit'))
    print('saved timing transfer weights',sha(raw),len(raw))

def load():
    stamp=read(ROOT/'identity.json')
    m=unzip(ART)
    check(m['signature']==stamp['signature']==fingerprint() and m['groups']==HR and
          sha(ART.read_bytes())==stamp['file'] and digest(m)==stamp['model'],'transfer model')
    for g,uid in m['ids'].items():
        check(g not in population.TEST and g not in population.DEVELOP and
              'fresh_fit'not in g and verified(g)[0]==uid,'training source')
    return m

def apply():
    m=load()
    spec,z,ids=tm.data([F])
    check(digest(spec)==m['spec'] and len(z)==408,'input scope')
    check(all(q['group']==prior.CURRENT for q in z),'wrong panel')
    check(not {q['seed']for q in z}&{x['seed']for g in HR for x in population.cases(g)},'overlap')
    out=prior.fixed(z)
    for key,h in heads(kernel.as_arrays(m['coefficients'])).items():
        for r in z:
            a=tm.bridge.offline(h,r,'increment')
            for mode in tm.MODES:
                label=key+'_'+mode
                rule=m['rules'][label]
                b=tm.offline(r,a,rule['cut'])
                c=tm.pre.apply_rules(rule['early'],r['lead'])or b
                out.append(select35.score(r,label,b,'transfer'))
                out.append(select35.score(r,label+'_lead',c,'transfer'))
    summary=select35.summarize(out)
    check(len(summary)==19 and all(r['n']==408 for r in summary),'all tasks')
    changes=[]
    for k,mode in product(('inc','removed'),tm.MODES):
        method=k+'_'+mode
        changes.extend(prior.review(out,method,other)for other in ('physical','wide_rule',method+'_lead'))
        if k=='removed':changes.append(prior.review(out,method,'inc_'+mode))
    table(ROOT/'counts.csv',summary)
    table(ROOT/'decisions.csv',out)
    table(ROOT/'paired.csv',changes)
    save(ROOT/'fresh.json',dict(panel=ids,frozen=digest(m),n=len(z)))
    for s in summary:print(*(s[t]for t in ('method','I','T','J','gain','loss','Tgain','both_miss_gain','unsafe')))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('operation',choices=['freeze','apply'])
    {'freeze':freeze,'apply':apply}[p.parse_args().operation]()
