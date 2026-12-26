"""Read verified pilot packets, never simulate or change the source archive (Python 3.6+)."""
import gzip
import hashlib
import json
import pathlib
import sys
import zipfile


def sha(b):
    return hashlib.sha256(b).hexdigest()


def diff(a,b):
    """Split CL table lookup from transition endpoints. Never infer geometry from CL.

    The archived first times are step STARTS. A state sample describes the end of
    that step. Add the 3 s step length only for state timestamps when reporting.
    """
    x,y=a['row'],b['row']
    keys=('case_id','level','seed','target_range_km','target_speed_mps','scenario_id')
    if any(x[k]!=y[k] for k in keys):
        raise ValueError('unpaired case')
    z={k:x[k] for k in keys}
    for k in ('hit','G','dD_km','dV_mps','failure_category'):
        z[k]=[x[k],y[k]]
    z['full']=all(len(d['steps'])==400 and all(e['committed'] for e in d['execution']) for d in [a,b])
    for data in (a,b):
        if z['full'] and (len(data['requests'])!=100 or len(data['plans'])!=25):
            raise ValueError('missing clock')
        if len(data['execution'])!=len(data['steps']):
            raise ValueError('missing execution')
        table=data['certified_cl_values']
        for s,e in zip(data['steps'],data['execution']):
            if e['committed'] and (not 0 <= e['certified_index'] < len(table)
                                   or table[e['certified_index']]!=e['certified_cl']):
                raise ValueError('wrong CL mapping')
            if list(s[8:11])!=[e['source'],e['target'],e['switches']]:
                raise ValueError('wrong geometry mapping')
    for key,step,fields in [
       ('plans',48,{'plan':(1,)}),
       ('requests',12,{'continuous':('continuous_cl','continuous_w'),'raw_cl':('continuous_cl',),
        'raw_w':('continuous_w',),'action':('action',),'dcl':('delta_cl',),'w':('requested_w',)}),
       ('execution',3,{'cl':('certified_cl',),'geometry':('source','target'),'source':('source',),
        'target':('target',),'switch_count':('switches',),'commit':('committed',),
        'actuation':('committed','certified_cl','source','target')}),
       ('steps',3,{'state':(2,3,4,5)})]:
        for name,cols in fields.items():
            changes=[i for i,(u,v) in enumerate(zip(a[key],b[key])) if any(u[c]!=v[c] for c in cols)]
            z[name]=[len(changes),step*changes[0] if changes else None]
    return z


def run(root):
    if sha((root/'complete.json').read_bytes())!='3b61dc02a390ad79e7d1397652de7118d3575d4fbe6f076915d3ba57787c79bc':
        raise ValueError('wrong receipt')
    done=json.loads((root/'complete.json').read_bytes().decode())
    if done['experiment']!='1715d507c37ff5b93abe16663b87eb5ca39ce7214c87e84be7d868e92aa98eaf' or done['flights']!=4286:
        raise ValueError('wrong pilot')
    def path(name):
        p=root/name
        if sha(p.read_bytes())!=done['files'][name]:
            raise ValueError(name)
        return p
    def read(name):
        p=path(name)
        raw=p.read_bytes()
        return json.loads((gzip.decompress(raw) if name.endswith('.gz') else raw).decode())
    def packets(tag,arms):
        d='packets/'+tag+'/'
        jobs=read(d+'jobs.json')
        receipt=read(d+'receipt.json')
        if jobs['key']!=receipt['key'] or jobs['experiment']!=done['experiment']:
            raise ValueError('job identity')
        found={}
        for b in receipt['blocks']:
            with zipfile.ZipFile(str(path(d+b))) as z:
                for name in z.namelist():
                    arm,idx=name.split('.')[:2]
                    if arm not in arms:
                        continue
                    obj=json.loads(gzip.decompress(z.read(name)).decode())
                    if (obj['key']!=jobs['key'] or obj['actor']!=jobs['models'][arm] or
                        obj['case']!=jobs['points'][int(idx)]['case'] or (arm,idx) in found):
                        raise ValueError('job mismatch')
                    # Compact before staging a whole batch in memory.
                    q=obj['data']
                    found[arm,idx]={k:q[k] for k in ('row','requests','execution','plans','steps','certified_cl_values')}
        if len(found)!=len(jobs['points'])*len(arms):
            raise ValueError('missing packets')
        return found
    def pairs(tag,u,v):
        a=packets(tag,[u,v])
        return [diff(a[u,str(i)],a[v,str(i)]) for i in range(len(a)//2)]
    results=[]
    for r in ('r01','r02','r03'):
        e=read('decisions/'+r+'.json')
        a=pairs(r+'_admit','parent','candidate')
        if len(a)!=192 or sum(int(x['hit'][1]) for x in a)!=e['gate']['candidate_metrics']['hits']:
            raise ValueError('unbound admission')
        s=pairs(r+'_screen','collector','proposal')
        t=[]
        if e['collector']!=e['champion_before']:
            x=packets(r+'_collect',['student'])
            y=packets(r+'_retained',['retained'])
            t=[diff(y['retained',str(i)],x['student',str(i)]) for i in range(320)]
            del x,y
        d='returns/'+r+'/'
        jobs=read(d+'jobs.json')
        labels=read(d+'advantages.json')
        samples=[]
        for i,slot in enumerate(jobs['selected']):
            baseline=read(d+'%02d_ref.json.gz'%i)['record']
            j=slot['index']
            trials=[]
            for k,tr in enumerate(slot['trials']):
                if tr['skipped'] is not None:
                    continue
                rec=read(d+'%02d_%d.json.gz'%(i,k))['record']
                if not (rec['actor']==baseline['actor']==e['collector'] and rec['case']==baseline['case']==slot['case']
                        and rec['intervention']==dict(index=j,action=tr['action'])
                        and rec['decisions'][j]['state_sha256']==baseline['decisions'][j]['state_sha256']):
                    raise ValueError('not paired')
                row=diff(baseline['data'],rec['data'])
                row.update(action6=tr['action'],trial=k)
                trials.append(row)
            samples.append(dict(case=slot['case'],index=j,group=slot['group'],decision=baseline['decisions'][j],
                                trials=trials,ref=baseline['data']['row']['hit']))
        if sum(len(x['trials']) for x in samples)!=labels['summary']['branches']:
            raise ValueError('incomplete trials')
        results.append(dict(round=r,admission=a,screen=s,train=t,samples=samples,
                            examples=labels['examples'],summary=labels['summary']))
    return dict(experiment=done['experiment'],complete_sha=sha((root/'complete.json').read_bytes()),rounds=results)


if __name__=='__main__':
    output=pathlib.Path(sys.argv[2])
    b=gzip.compress(json.dumps(run(pathlib.Path(sys.argv[1])),allow_nan=False,separators=(',',':')).encode())
    with output.open('xb') as f:
        f.write(b)
    print(len(b),sha(b))
