"""Audit action support on previously diagnosed cases only after the selector is frozen."""
from .advantage import frozen
from .rollout import *
PRE=OPS/'diagnosis_39763533'
HISTORY={
    '十五代命中历史.csv':'558ea3974205275f2d581d0083e98712505f0a5e80bbf216b839181283879fe7',
    '退步8例.csv':'8d9699a28eb9a2e33a2047307c615b68751c9af3b17a60ef0141475834b96918',
    '长期未命中12例.csv':'ca43917014dd5a261e4fe53d0068084891bf268fe25d774078f01d772c64405c'}

def load(name):
    p=PRE/name
    check(file_sha256(p)==HISTORY[name],"bad prior diagnosis")
    with p.open(encoding='utf-8-sig')as f:
        return {int(z['seed']):z for z in csv.DictReader(f) if z.get('split','dev')=='dev'}

def audit():
    sha=frozen()[0]
    earlier=load('退步8例.csv')
    always=load('长期未命中12例.csv')
    hist=load('十五代命中历史.csv')
    check(set(hist)==set(keys('dev')) and len(earlier)==8 and len(always)==12,"group mismatch")
    rows=[]
    for k,raw in archive(15,True):
        r=hist[k];h=bool(raw["row"]["hit"])
        check(h==(r['morph_v15']=='命中'),"hit history drift")
        reg=int(r['morph_hit_count'])>0 and not h
        fixed_only=not h and int(r['morph_hit_count'])==0 and int(r['fixed_hit_count'])>0
        check((k in earlier)==reg and (k in always)==(not h and not reg and not fixed_only),"group changed")
        group="hit" if h else "regressed" if reg else "fixed_only" if fixed_only else "never"
        old=earlier.get(k,{})
        when=float(old['first_w_request']) if old.get('first_w_request') else None
        first=[]
        for q in raw['requests']:
            a=neighbor(q['t'],q['continuous_w'],q['action'])
            if a is not None:
                first.append((q['t'],W[a%6]))
        matches=None
        if when is not None:
            q=raw['requests'][int(when/12)]
            check(q['requested_w']==float(old['new_discrete_w']),"prior request mismatch")
            matches=bool(first and first[0]==(when,float(old['old_discrete_w'])))
        rows.append(dict(k=k,group=group,v14=r['morph_v14']=='命中',v15=h,
               count=len(first),at=first[0][0] if first else None,
               neighbor=first[0][1] if first else None,
               old_diff=when,at_correction=when%48==0 if when is not None else None,
               previous_single_hit=old.get('single_hit',''),covered=matches,
               old_late_hit=old.get('oldrest_hit',''),old_initial_hit=old.get('oldfirst_hit',''),
               same_geometry=(old.get("changed_geometry_pair")=="0") if reg else None))
    table('trigger_coverage.csv',rows)
    check(len(rows)==120,"incomplete")
    print([ (x["k"],x["old_diff"],x["previous_single_hit"],x["at"],x["covered"]) for x in rows if x['group']=='regressed'])
    de=OUT/'dev_result.json'
    if de.exists():
        check(read(de)["frozen"]==sha,"coverage identity")
        for r in rows:
            k=r['k']
            d=unpack(OUT/'dev_policy'/f'{k}.json.gz')
            e=d['event']
            check(d['frozen']==sha and ((e['t'],W[e['alt']%6]) if e else (None,None))==(r["at"],r["neighbor"]),"inconsistent opportunity")
            r.update(applied=bool(e and e["decision"]["apply"]),new_hit=d["flight"]["row"]["hit"],
                     score=e['decision']['score'] if e else None)
        table("group_pairs.csv",rows)
        parts={}
        for group in ('hit','regressed','never','fixed_only'):
            g=[x for x in rows if x['group']==group]
            parts[group]=dict(n=len(g),eligible=sum(x['count']>0 for x in g),changed=sum(x['applied']for x in g),
                              before=sum(x['v15']for x in g),after=sum(x['new_hit']for x in g))
        save(OUT/"group_audit.json",dict(frozen=sha,history=HISTORY,parts=parts))
        print(parts)
if __name__=='__main__':audit()
