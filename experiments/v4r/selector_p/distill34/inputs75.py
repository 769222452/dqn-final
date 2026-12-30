"""Nested fit-only parent outcomes and observed earlier continuations.

The expensive bank check is isolated from scoring. No held task contributes
its parents' fitted labels to an outer training split. Auxiliary response
models have the same development history as the registered fit diagnostics.
"""
from itertools import combinations
from pathlib import Path
import math

from bench import D, read, readt, save, sha, digest, check, table, unpack, row, verified
import timed39,align61,precheck74,value35,advance39,phase39
from learn34 import at

OUT=D/'reports/inputs75'
REJECT={'EXECUTION_REJECTED','CERTIFICATION_REJECTED'}


def concise(info):
    check(info['hit']in(0,1) and math.isfinite(info['G']),'outcome')
    return dict(hit=info['hit'],G=info['G'],unsafe=info['violation'],early=int(info['time']<1200),
                reject=int(info['reason']in REJECT))


def programs(src):
    out={s:{}for s in src}
    ids={}
    for g in precheck74.NAMES:
        before,base=verified(g)
        for family,module in (('phase',phase39),('advance',advance39)):
            name=family+'_'+g
            uid,records=verified(name)
            ids[name]=uid
            plan=read(D/'runs'/name/'plan.json')
            j=module.START
            check(j*48==precheck74.FAMILIES[family] and before==plan['reference'],'reference')
            eligible=set()
            for x in read(D/'runs'/g/'plan.json')['tasks']:
                s=x['seed'];key=s+'_I'
                r=unpack(before,key,base[key]['sha'])
                if len(r['decisions'])<=j:continue
                state=r['decisions'][j]
                if not module.eligible(at(state)):continue
                eligible.add(s)
                k=s+'_B'
                pack=unpack(uid,k,records[k]['sha'])
                check(state==pack['decisions'][j] and len(state['obs'])==30 and
                      all(map(math.isfinite,state['obs'])),'decision state')
                check(len(plan['programs'][s])==6 and set(pack['trials'])==set(plan['programs'][s]),'menu')
                actions={}
                for name2,v in sorted(pack['trials'].items()):
                    precheck74.equality(pack,v,j*48)
                    actions[name2]=concise(row(v))
                out[s][family]=dict(obs=state['obs'],actions=actions)
            check(eligible==set(plan['programs']) and len(eligible)==len(records),'eligibility flags')
    return out,ids


def parents(bank,src):
    indexed={}
    tile_sets={}
    for i,_,te in value35.folds(bank):
        check(all(int(src[r['seed']]['fold'])==i for r in te),'outer fold')
        indexed[i]=te
        tile_sets[i]={r['tile']for r in te}
    check(all(not tile_sets[a]&tile_sets[b] for a,b in combinations(indexed,2)),'reuse tile')
    output=[];traces=[]
    for count in (1,2):
        for held in combinations(indexed,count):
            tiles=set.union(*(tile_sets[i]for i in held))
            tr=[r for r in bank if r['tile']not in tiles]
            check(len(tr)+sum(len(indexed[i])for i in held)==len(bank),'split coverage')
            model=align61.model(tr)
            marker='-'.join(map(str,held))
            traces.append(dict(exclude=marker,fit_tasks=len(tr),fit_hash=digest([r['seed']for r in tr]),
                         omitted_tiles=digest(sorted(tiles)),fit_tiles=len({r['tile']for r in tr})))
            for i in held:
                for r in indexed[i]:
                    x=src[r['seed']]
                    action,ans=align61.evaluate(model,r)
                    if count==1:
                        check(x['selected']==action and x['JG']==ans['G'] and
                              int(x['J'])==ans['hit'],'outer re-evaluation')
                    output.append(dict(seed=r['seed'],fold=i,exclude=marker,action=action,**concise(ans)))
            print(marker,len(tr),len(output),flush=True)
    check(len(output)==5*len(bank),'training or panel missing')
    return output,traces


def main():
    src,origin=precheck74.source()
    entries,uid=programs(src)
    print('early menus',sum(len(t) for t in entries.values()),flush=True)
    spec,bank,ids=timed39.data(align61.GROUPS)
    ref=read(D/'freeze/timing.json')
    check(len(src)==len(bank)==868 and ids==ref['training'] and
          digest(spec)==digest(ref['policy']['controller']['spec']),'source cohort')
    labels,parts=parents(bank,src)
    save(OUT/'early.json',entries)
    table(OUT/'parents.csv',labels)
    table(OUT/'folds.csv',parts)
    save(OUT/'receipt.json',dict(inputs=uid,training=digest(ids),support=origin,
            registration=sha((D/'EARLY75_ZH.md').read_bytes()),code=sha(Path(__file__).read_bytes()),
            files={k:sha((OUT/k).read_bytes())for k in ('early.json','parents.csv','folds.csv')}))


if __name__=='__main__':main()
