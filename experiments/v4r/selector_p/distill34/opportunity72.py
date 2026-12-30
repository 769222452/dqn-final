"""Separate missed selections from gaps in measured training programs.

Oracle counts here look at complete training outcomes retrospectively. They
are not policy scores, targets for learning, or physical upper bounds.
"""
from pathlib import Path
from collections import Counter
from bench import D, read, readt, save, sha, digest, check, table

OUT=D/'reports/opportunity72'


def classify(ref, choice, outcomes):
    check('I' in outcomes and choice in outcomes and set(outcomes.values())<={0,1},'choices')
    check(ref['pattern']==ref['I']+ref['T'] and ref['pattern']in ('00','01','10','11'),'baseline')
    check(int(ref['I'])==outcomes['I'] and int(ref['hit'])==outcomes[choice],'mismatch')
    if outcomes[choice]:return 'success'
    if outcomes['I']:return 'incumbent_available'
    if any(outcomes.values()):return 'other_option_available'
    return 'no_observed_success'


def case(r,ref,extra,sparse,timed):
    check(r['seed']==extra['seed']==ref['seed'] and r['tile']==extra['tile']==ref['tile'] and
          r['group']==ref['source'] and ref['pattern']==extra['pair'],'mismatched sources')
    check(r['teacher']['hit']==int(ref['T']) and ref['policy']=='timing','wrong teacher or actor')
    choices=['I']
    for j,options in sorted(r['menu'].items()):
        for action in options:
            # Exactly the conditional timing substitution allowed by the frozen method.
            new=timed.offline(r,action,0.)
            check(new not in choices,'duplicate arm')
            choices.append(new)
    observed={a:sparse.outcome(r,None if a=='I'else a) for a in choices}
    selected=ref['action']
    outcome={a:t['hit'] for a,t in observed.items()}
    status=classify(ref,selected,outcome)
    check(float(ref['G'])==observed[selected]['G'],'score drift')
    check(all(not q['hit'] or (q['time']==1200 and not q['violation'] and abs(q['d'])<=5 and
                                abs(q['v'])<=25) for q in observed.values()),'invalid success')
    wins=[a for a in choices if outcome[a]]
    # The older coverage inventory includes diagnostic-only early actions.
    check(not wins or int(extra['found']),'inconsistent witness')
    return dict(seed=r['seed'],tile=r['tile'],fold=int(ref['fold']),source=ref['source'],
         pattern=ref['pattern'],I=outcome['I'],T=int(ref['T']),J=outcome[selected],
         selected=selected,programs=len(choices)-1,observed_success=int(bool(wins)),
         winning_alternatives=sum(a!='I'for a in wins),winning_actions=' '.join(wins),
         status=status,other_diagnostic_success=int(not wins and int(extra['found'])),
         d_I=r['base']['d'],v_I=r['base']['v'],d_J=observed[selected]['d'],v_J=observed[selected]['v'])


def aggregate(g,vals):
    check(len(vals)==len({z['seed']for z in vals})>0,'duplicate or empty')
    ct=Counter(x['status']for x in vals)
    nums={k:sum(x[k]for x in vals)for k in ('I','T','J','observed_success','other_diagnostic_success')}
    check(nums['J']==ct['success'] and nums['observed_success']==ct['success']+
          ct['incumbent_available']+ct['other_option_available'] and
          sum(ct.values())==nums['observed_success']+ct['no_observed_success'],'classification')
    return dict(group=g,n=len(vals),**nums,keep_I=ct['incumbent_available'],
                choice_miss=ct['other_option_available'],no_success=ct['no_observed_success'])


def main():
    import align61,timed39,sparse39
    rule=read(D/'freeze/timing.json')
    _,data,ids=timed39.data(align61.GROUPS)
    check(rule['training']==ids and len(data)==868 and rule['policy']['cut']==0.,'fit or timing')
    src=D/'reports/support67'
    ref=read(src/'receipt.json')
    check(sha((src/'cases.csv').read_bytes())==ref['files']['cases.csv'] and
          digest(ids)==ref['training'],'source')
    records=[q for q in readt(src/'cases.csv') if q['policy']=='timing']
    rows={q['seed']:q for q in records}
    inventory=[];hashes={}
    for group in align61.GROUPS:
        path=D/'reports'/('cover44_'+group)/'cases.csv'
        inventory+=readt(path)
        hashes[group]=sha(path.read_bytes())
    cover={x['seed']:x for x in inventory}
    check(len(cover)==len(inventory)==len(data)==len(rows)==len(records),'cardinality')
    entries=[case(r,rows[r['seed']],cover[r['seed']],sparse39,timed39)for r in data]
    counts=[aggregate('all',entries)]
    for k in ('pattern','source','fold'):
        for g in sorted(set(x[k]for x in entries)):
            counts.append(aggregate(k+'_'+str(g),[x for x in entries if x[k]==g]))
    files={'cases.csv':entries,'summary.csv':counts,'misses.csv':[x for x in entries if not x['J']]}
    for name,values in files.items(): table(OUT/name,values)
    save(OUT/'receipt.json',dict(training=digest(ids),support=ref['files']['cases.csv'],inventory=hashes,
          code=sha(Path(__file__).read_bytes()),fit_only=True,deployed=False,
          files={k:sha((OUT/k).read_bytes())for k in files}))
    for r in counts[:5]: print(r)


if __name__=='__main__':main()
