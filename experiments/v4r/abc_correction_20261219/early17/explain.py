"""Post-freeze diagnosis. Historic actions are never substituted for evaluated outcomes."""
from .analysis import *
def examine():
    panels_cmp={}
    for s in ['hold','dev','repeat']:
        q=group(s)
        fixed,learn=q['constant'],q['final']
        panels_cmp[s]=dict(same_hit=sum(r['hit']==y['hit'] for r,y in zip(fixed,learn)),
            same_G=sum(r['G']==y['G']for r,y in zip(fixed,learn)),
            same_terminal=sum((r['dD'],r['dV'])==(y['dD'],y['dV']) for r,y in zip(fixed,learn)),
            same_history=sum(r['path']==y['path']for r,y in zip(fixed,learn)),
            same_base=sum(r['n_state']==0 for r in learn))
    k=45314092
    b=get('base',k); y=get('final',k);a=get('constant',k)
    for candidate in (y,a):
        equivalent(candidate,b)
        check(not candidate['row']['hit'] and candidate['relay']['touched']==0 and
              len(candidate['requests'])==100 and all(step['requested_w']>0 for step in candidate['requests']),'092 control')
    items={}
    for name in ['base','d00','d01']:
        f=old_root.parent/'flights'/name/f'{k}.json.gz'
        receipt=load(old_root.parent/'receipts'/('dev.json'if name=='base'else'diagnostic.json'))
        s=next(r for r in receipt['records'][name]if r['seed']==k)
        z=load(f);d=z['data'];r=d['row']
        check(z['case']==CASES[k]and z['digest']==digest(d)and z['key']==receipt['protocol']and
            z['key']=='491c7ae73210f943178142e85df4690988e54102561f958a337cd9336516f9cf'and
            file_sha256(f)==s['sha256'],'prior diagnosis receipt')
        c.validate_outcome(r,cfg=c.CFG)
        audit.execution(d);audit.outcome(d,CASES[k]['target'])
        if name=='base':equivalent(b,d)
        else:check(r['hit'] and r['t_end']==1200,'not a witness')
        put(R/'history_39772946'/f'case092_{name}.json.gz',f.read_bytes())
        items[name]=dict(hit=r['hit'],initial_cl=d['relay']['lift'][2],dd=r['dD_km'],dv=r['dV_mps'],margin=r['min_margin'],sha=s['sha256'])
    group_rows=group('repeat')
    q=[i for i,(x,y)in enumerate(zip(group_rows['constant'],group_rows['final']))if x['hit']!=y['hit']]
    changed=[]
    for idx in q:
        x=group_rows['constant'][idx];z=group_rows['final'][idx]
        d=get('final',x['k']);control=get('constant',x['k'])
        delta=changes(control,d)
        end=z['start']+z['duration']
        check(x['hit'] and not z['hit'] and z['start']==0 and delta['first_shape']==end,'timing')
        changed.append(dict(k=x['k'],end=end,fixed_D=x['dD'],fixed_V=x['dV'],learned_D=z['dD'],learned_V=z['dV'],**delta))
    check(len(changed)==2,'paired discrepancies')
    table('repeat_timing.csv',changed)
    summary=dict(timing=changed,old_092=items,identity=panels_cmp,dev092_levels=dict(Counter(str(r['requested_w'])for r in y['requests'])))
    save(R/'explanation.json',summary)
    print(summary)
if __name__=='__main__':examine()
