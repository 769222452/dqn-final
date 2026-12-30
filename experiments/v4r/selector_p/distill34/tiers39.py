"""Read-only review of ideal nearest vs tolerant lower tie in the option heuristic.
Retain the actual executed command for every replay and every training label.
"""
from bench import *
import types, argparse
from learn34 import at
import energy35, improve38, population
from response34 import LEVELS, level
from improve38 import tier

def reference():
    cmd=energy35.command
    # Audit copy of the proposal function, not a patch to the online actor or simulator.
    return types.FunctionType(cmd.__code__,{**cmd.__globals__,'level':tier})

def check_row(mode,u,beta,check_tie):
    cnt=Counter()
    for r in u['data']['requests']:
        w=r['continuous_w'];call=r['requested_w']
        hit=LEVELS[tier(w)]
        check(abs(call-hit)<1.e-12,'wrong six-level execution')
        cnt['requests']+=1
        cnt['w_disagrees']+=int(tier(w)!=level(w))
    if mode=='joint':return cnt
    for q in u['decisions']:
        if q['index']<max(energy35.clock(mode),17):continue
        p=at(dict(q,action=q['base']))
        cnt['points']+=1
        options=(p.lower[5],p.upper[5],p.student[5])
        if not any(tier(w)!=level(w) for w in options):continue
        cnt['tie_inputs']+=1
        # The history argument is unused after the third phase begins.
        original=energy35.command((),p,mode,beta)
        check(original==q['action'],'different nominal choice on the recorded state')
        alt=check_tie((),p,mode,beta)
        cnt['changed_proposal']+=int(alt!=original)
        cnt['different_level']+=int(tier(original[5])!=tier(alt[5]))
    return cnt

def run(group):
    check(group in population.LEARN,'training only')
    k='energy_'+group
    uid,rs=verified(k,True)
    model=read(D/'runs'/k/'plan.json')['aux']
    beta=np.asarray(model['forecast']['beta'])
    check_tie=reference()
    saved=[];sums=Counter()
    for j,r in sorted(rs.items()):
        u=unpack(uid,j,r['sha'])
        for mode,v in sorted(u['trials'].items()):
            if v is None:continue
            z=check_row(mode,v,beta,check_tie)
            sums.update(z)
            saved.append(dict(seed=r['seed'],mode=mode,hit=row(v)['hit'],
               **{a:z[a] for a in ('requests','w_disagrees','points','tie_inputs','changed_proposal','different_level')}))
    out=D/'reports/levels39'
    table(out/(group+'.csv'),saved)
    save(out/(group+'.json'),dict(summary=dict(sums),source=uid,entry=sha(Path(__file__).read_bytes()),
        tie_definition=sha(Path(improve38.__file__).read_bytes()),
        scope='On-policy plan comparisons only. No closed-loop performance attributed to a changed proposal.'))
    print(group,len(saved),dict(sums))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='+',choices=population.LEARN)
    for group in p.parse_args().groups:run(group)
