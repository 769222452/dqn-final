"""Produce side-by-side development evidence with disjoint historical subgroups."""
from .protocol import *
from . import consensus
from .evaluate import baseline
from collections import defaultdict
from math import comb
PANEL=PREV.parent/'diagnosis_39763533'
NAMES={'main':'','direct':'control_','median':'consensus_'}
def rows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def truth(v):
    check(v in ('True','False'),'improper boolean')
    return v=='True'
def compare_selected(p,q):
    check(sorted(p)==sorted(q),'unpaired')
    data=np.array([[int(q[k]['hit'])-int(p[k]['hit']),q[k]['G']-p[k]['G']]for k in sorted(p)])
    sample=np.random.default_rng(RULE['bootstrap']).integers(0,len(p),(20000,len(p)))
    ci=np.quantile(data[sample].mean(1),[.025,.975],axis=0).T
    a=int(np.sum(data[:,0]>0));b=int(np.sum(data[:,0]<0));n=a+b
    return dict(n=len(p),gains=a,losses=b,net=a-b,G=float(data[:,1].mean()),ci=ci.tolist(),
                p=min(1.,sum(comb(n,i) for i in range(min(a,b)+1))*2./2**n))
def main():
    pending={};signature={}
    for group,name,n in [('long12','长期未命中12例.csv',12),('regressed8','退步8例.csv',8)]:
        f=PANEL/name;signature[name]=file_sha256(f)
        data=rows(f)
        check(len(data)==n,'history size')
        for r in data:
            k=int(r['seed'])
            check(k not in pending and k in keys('dev') and not truth(r['v15_hit']),'historical case mismatch')
            pending[k]=(group,r)
    out=dict(inputs=signature,diagnostic_only=True,independent=False)
    for split in ('hold','dev'):
        bases=baseline(split)
        by={'v15':{k:bases[k]['row']for k in keys(split)}};combined={}
        for k,b in sorted(by['v15'].items()):
            group='hit' if b['hit'] else 'other_miss'
            if split=='dev' and k in pending:
                group,r=pending[k]
                check(not b['hit'] and abs(float(r['v15_dD_km'])-b['dD_km'])<1.e-6 and
                      abs(float(r['v15_dV_mps'])-b['dV_mps'])<1.e-6,'wrong parent vs historical')
            combined[k]=dict(k=k,group=group,base=b['hit'],target_km=b['target_range_km'],target_mps=b['target_speed_mps'],
                           D0=b['dD_km'],V0=b['dV_mps'],G0=b['G'])
        stats={}
        for m,prefix in NAMES.items():
            r=read(ROOT/(prefix+split+'_report.json'))
            raw=rows(ROOT/(prefix+split+'_pairs.csv'))
            check(len(raw)==r['n']==len(by['v15']),'incomplete comparison')
            by[m]={}
            for d in raw:
                k=int(d['k'])
                check(k not in by[m],'repeated case')
                check(truth(d['base'])==combined[k]['base'],'mismatched hit')
                f=ROOT/(prefix+split)/(str(k)+'.json.gz')
                check(file_sha256(f)==r['files'][str(k)],'trial changed')
                z=unpack(f)
                if m=='median':consensus.verify(k,z)
                x=z['flight']['row']
                check(truth(d['new'])==x['hit'] and float(d['G1'])==x['G'] and float(d['dD1'])==x['dD_km'] and
                      float(d['dV1'])==x['dV_mps'],'drifting result')
                by[m][k]=x
                combined[k].update({m+'_'+label:value for label,value in
                      dict(hit=x['hit'],D=x['dD_km'],V=x['dV_mps'],G=x['G'],category=x['failure_category'],
                           time=d.get('t',d.get('first_change')),request=d.get('tag','median')).items()})
            check(c.summary(list(by[m].values()))==r['candidate'],'broken final summary')
            counts={}
            for group in sorted({a['group'] for a in combined.values()}):
                cases=[x for x in combined.values() if x['group']==group]
                counts[group]=dict(n=len(cases),hits=sum(z[m+'_hit'] for z in cases),
                     gained=[z['k'] for z in cases if not z['base'] and z[m+'_hit']],
                     lost=[z['k'] for z in cases if z['base'] and not z[m+'_hit']])
            stats[m]=counts
        deltas={a+'_'+b:compare_selected(by[a],by[b]) for a in by for b in by if a!=b}
        out[split]=dict(groups=stats,deltas=deltas)
        write_table('summary_'+split+'.csv',list(combined.values()))
    save(ROOT/'summary.json',out)
    print('Verified all scenario IDs, per-case outcomes and previous 12/8 attribution.')
    print(out['dev']['groups'])
if __name__=='__main__':main()
