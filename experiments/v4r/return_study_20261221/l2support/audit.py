"""Verify the sealed reference population before admitting an endpoint."""
import csv, gzip, json, math, tarfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import numpy as np
import run
from return_study import cohorts as co
from return_study.records import require as ok, put, sha, digest, encode, strict
from return_study.diagnose import csvfile
from target_rl.plan_identity import source_identity, content_hash, dependency_manifest
from target_rl.scenario import scenario, density_field
from target_rl.v4r.validation import validate_outcome

HERE=Path(__file__).parent
F=HERE/'protocol.json'
ok(sha(F.read_bytes().replace(b'\r\n',b'\n'))=='28cc5a27998de484a821baae6329b34c01c3cabafde738cc0ead966d2048b13f','protocol changed')
P=json.loads(F.read_bytes())
S=range(18260400,18260460)
MODES=('fixed','morph')
CF=co.CFG
FIELDDIGEST='198874f66ef3707938f531686edd91b080cdd9a226c1e22dbcdbfee65eec4fc1'


def rank(kind,v):
    return sha(encode([P["role_salt"],kind,v]))


BUILD=set(sorted(S,key=lambda z:rank('field',z))[:40])
PROBE=set(S)-BUILD


def write_csv(out,rows):
    ok(rows and all(set(r)==set(rows[0]) for r in rows),'empty or malformed table')
    csvfile(out,rows,list(rows[0]))


def fields(ops,meta):
    path=ops/'l2_fields_20261221.bin'
    ok(sha(path.read_bytes())==FIELDDIGEST,'Linux input identity')
    mat=np.fromfile(path,dtype='<f8').reshape(860,641)
    seeds=list(S)+[s for start,n in P['splits'].values() for s in range(start,start+2*n)]
    info={}
    for seed,vals in zip(seeds,mat,strict=True):
        sc=scenario('L2',seed,CF)
        grid,ratio=density_field(sc,CF)
        h=sha(np.asarray([grid,vals],dtype='<f8').tobytes())
        diff=float(abs(vals-ratio).max())
        ok(diff<2e-14 and np.isfinite(vals).all() and (vals>0).all(),'field changed')
        if seed in S:
            ok(meta['fields'][str(seed)]==h,'wrong reference density')
        info[seed]=dict(**asdict(sc),linux_field_sha256=h,local_max_abs_diff=diff)
    ok(len(info)==len({r["linux_field_sha256"] for r in info.values()})==860,'field reuse')
    return info


def margins(ex):
    lim=CF['mission']['limits']
    out={}
    for key,z,interval,unit in [('altitude','h_m',lim['altitude_m'],1e4),
        ('velocity','V_mps',lim['velocity_mps'],1e3),('gamma','gamma_rad',lim['gamma_rad'],.1),
        ('mach','Mach',CF['mission']['mach_support'],1.)]:
        out[key+'_lower']=(ex[z][0]-interval[0])/unit
        out[key+'_upper']=(interval[1]-ex[z][1])/unit
    for key,z,c in [('dynamic_pressure','q_pa','dynamic_pressure_pa_max'),
                    ('heat_flux','heat_wm2','heat_proxy_wm2_max'),('load_factor','load_g','load_factor_g_max')]:
        out[key]=1-ex[z][1]/lim[c]
    return out


def check_record(buf,row,meta):
    cid=row['case_id']
    ok(sha(buf)==row['trace_sha256'],'receipt '+cid)
    record=json.loads(gzip.decompress(buf),object_pairs_hook=strict)
    d=record['data']
    ok(digest(d)==record['sha256'],'payload '+cid)
    p=d['plan']; x=d['raw']; st=x['evidence_stats']; tr=d['steps']
    sid,k,mode=row['seed'],row['k'],row['mode']
    ok(p['scenario']==asdict(scenario('L2',sid,CF)) and p['mode']==mode and
       p['case_id']==cid==f's{sid}_p{k:02d}_{mode}' and p['pair_id']==row['pair_id']==cid.rsplit('_',1)[0]
       and p['k']==k and p['subset']==['A','B1','B2'][k//12] and
       p['cl']==[row['cl1'],row['cl2']] and p['w']==[row['w1'],row['w2']]
       and (mode!='fixed' or p['w']==[0.,0.]) and x['seed']==sid and x["level"]=='L2',
       'schedule '+cid)
    ok(d['experiment'] in (P['experiment'],meta['prior']) and d['start_geometry']=='F8D_01351'
       and d['fixed_index']==1262 and d['complete'] is row['complete'] and d['status']==row['status'],
       'origin '+cid)
    validate_outcome(x,context=cid,cfg=CF)
    clean=x["reason"]=="END"
    ok(clean is row['complete'] and row['status']==('END' if clean else x['failure_category'])
       and row['reason']==x['reason'] and row["physical_violation"] is x['physical_violation']
       and row["min_margin"]==x["min_margin"] and row['committed_steps']==st['committed_steps']
       and row['t_end']==x['t_end']==3*st['committed_steps']
       and len(tr)==st['attempted_steps'] and st["committed_steps"]==sum(x["channels"].values())
       and (not clean or (len(tr)==400 and not x['failed'] and x['feasible'] and
       not x['physical_violation'] and st['actual_truth_violation_steps']==0)), 'terminal '+cid)
    ok(row['D_km']==(x['range_km'] if clean else None) and row['V_mps']==(x['V_end'] if clean else None)
       and (x['range_km'],x['V_end'],x['h_end'])==(row['last_D_km'],row['last_V_mps'],row['last_h_m']),
       'endpoint '+cid)
    ex=st["quantity_extrema"]
    ok(all(math.isfinite(a) and math.isfinite(b) and a<=b for a,b in ex.values()),'nonfinite extrema')
    low=margins(ex); orig=st['minimum_margins']
    ok(set(low)==set(orig) and max(abs(v-orig[k]) for k,v in low.items())<1e-10
       and abs(min(low.values())-x['min_margin'])<1e-9 and (not clean or min(low.values())>=-1e-7),
       'margin discrepancy '+cid)
    ok(d['columns']==('start_s end_s requested_CL requested_w h_m V_mps gamma_rad D_km source_index '
      'target_index transition_start_s fraction_end cumulative_switches cumulative_min_margin reason').split(),
      'schema')
    stage=0
    for i,z in enumerate(tr):
        stage=int(i>=200)
        ok(len(z)==15 and z[0]==i*3 and z[1]==3*min(i+1,st["committed_steps"])
           and z[2]==p['cl'][stage] and z[3]==p['w'][stage] and 0<=z[8]<2091 and 0<=z[9]<2091
           and 0<=z[11]<=1 and all(map(math.isfinite,z[:-1])) and
           (mode!='fixed' or z[8]==z[9]==1262 and z[12]==0) and
           z[-1]==(x['reason'] if i==len(tr)-1 else None),'step '+cid)
    ok(tr[-1][4:6]==[x['h_end'],x['V_end']] and tr[-1][7]==x['range_km'] and
       tr[-1][12:14]==[x['n_switches'],x['min_margin']], 'last step '+cid)
    return dict(**row,subset=p['subset'],origin=d['experiment'],steps_logged=len(tr),
                **low,**{key+'_'+suffix:ex[key][i] for key in ['h_m','V_mps','Mach','q_pa','load_g','heat_wm2','gamma_rad']
                for i,suffix in enumerate(('min','max'))}),p


def audit(ops,out):
    file=ops/'results.tar'
    ok(sha(file.read_bytes())==P['archive'],'unexpected archive')
    with tarfile.open(file,'r:') as tar:
        names=[k.name for k in tar if k.isfile()]
        ok(len(set(names))==len(names),'duplicate tar path')
        def read(k):
            return tar.extractfile('results/'+k).read()
        done=json.loads(read("done.json"))
        ok(done['experiment']==P['experiment'] and done['records']==4320,'missing receipt')
        for k,h in done['files'].items():
            ok(sha(read(k))==h,k)
        meta=json.loads(read("identity.json"))
        prior=json.loads(read("prior.identity.json"))
        for d in [meta,prior]:
            ok(digest({k:v for k,v in d.items() if k!='id'})==d['id'] and d['config']==CF
               and d['physical']['sha256']==P['physical'] and d['source']['source_clean']
               and d['source']['commit']==P['source'] and d['fields']==meta['fields'],'identity')
        ok(meta['id']==P['experiment'] and prior['protocol']==meta['protocol'] and meta['plans_id']==prior['plans_id'],
           'resume changed experiment')
        src=source_identity(run.ROOT)
        ok(src['commit']==P['source'] and src['source_clean'] and content_hash(CF)==P['config']
           and dependency_manifest(CF,run.ROOT,active_only=True)['sha256']==P['physical'],'runtime drift')
        info=fields(ops,meta)
        meta['prior']=prior['id']
        rows=[json.loads(line) for line in read('flights.jsonl').splitlines()]
        ok(len(rows)==len(set(r['case_id'] for r in rows))==4320 and
           {(r['seed'],r['k'],r['mode']) for r in rows}=={(s,k,a) for s in S for k in range(36) for a in MODES},
           'missing/repeated schedule')
        digests={r['case_id']:r['trace_sha256'] for r in rows}
        ok(len(set(digests.values()))==4320 and set(read('records.sha256').decode().splitlines())==
           {h+'  records/'+c+'.json.gz' for c,h in digests.items()} and
           len([k for k in names if k.startswith('results/records/')])==4320,'raw hashes')
        ok(read("primary.jsonl")==b"".join(read("flights.jsonl").splitlines(keepends=True)[:2880])
           and all((i<2880)==(r['k']<24) for i,r in enumerate(rows)),'stage order')
        valid=[]; plans=[]; pairs={}
        for row in rows:
            r,p=check_record(read('records/'+row['case_id']+'.json.gz'),row,meta)
            valid.append(r);plans.append(p)
            data=(p['scenario'],p['cl'],p['ij'])
            ok(pairs.setdefault(p['pair_id'],data)==data,'mismatched control pair')
        ok(len(pairs)==2160 and digest(plans)==meta['plans_id'],'frozen plans')
        ok(sum(r['origin']==meta['prior'] for r in valid)==done['existing'],'resumed count')
        old=json.loads(read("blind.audit.json"))
        result=dict(sha256=P['archive'],experiment=meta['id'],config=P['config'],physical=P['physical'],
            historical_gate=old['gate'],old_flip={k:{s:t['30']['maximum'] for s,t in v.items()}
            for k,v in old['shifts'].items()},records=len(valid),pairs=len(pairs),resumed=done['existing'],
            steps=sum(r["steps_logged"] for r in valid),committed=sum(r["committed_steps"] for r in valid),
            density_field_max_diff=max(x["local_max_abs_diff"] for x in info.values()))
        for k in ('identity.json','prior.identity.json','done.json','validation.json','records.sha256',
                  'primary.seal.json','blind.open.json','blind.audit.json','flights.jsonl'):
            put(out/'original'/k,read(k))
    write_csv(out/'audited_flights.csv',valid)
    write_csv(out/'fields.csv',list(info.values()))
    put(out/'audit.json',encode(result))
    return valid, info
