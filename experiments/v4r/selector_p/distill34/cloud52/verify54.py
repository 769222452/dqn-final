"""Read-only audit of the separate pilot, including the full archived xz trajectories."""
import io,tarfile,math
from design52 import *
import pilot54,panel54
from unpack52 import hashed
from independent44 import endpoint,paired
from compare34 import difference
from student34 import first_change
from pilot54 import ROLES

def score(rows):
    check(len(rows)==len({w['seed']for w in rows})==544 and
          set(Counter(r['tile']for r in rows).values())=={4},'pilot denominator')
    table_rows=[]
    for m in ROLES:
        totals=Counter(v[m]['reason']for v in rows)
        hits={pair:sum(v[m]['hit']for v in rows if v['pair']==pair)for pair in ['00','01','10','11']}
        counts=Counter(v['pair']for v in rows)
        wall=np.array([v['wall_'+m] for v in rows]);high=np.array([v['high_'+m]for v in rows])
        check((wall>=high).all()and (high>=0.).all()and np.isfinite(wall).all(),'timing')
        total=sum(hits.values())
        reject=lambda v:v['reason']in ('EXECUTION_REJECTED','CERTIFICATION_REJECTED')
        table_rows.append(dict(role=m,n=len(rows),hit=total,return_mean=math.fsum(v[m]['G']for v in rows)/len(rows),
                 **{'n_'+p:counts[p]for p in hits},**{'kept_'+p:n for p,n in hits.items()},
                 lost_I=counts['10']+counts['11']-hits['10']-hits['11'],
                 teacher_gap=counts['01']+counts['11']-hits['01']-hits['11'],
                 violations=sum(v[m]['violation']for v in rows),early=sum(v[m]['time']<1200 for v in rows),
                 reject=sum(reject(v[m])for v in rows),new_unsafe_I=sum(v[m]['violation']>v['I']['violation']for v in rows),
                 new_early_I=sum(v[m]['time']<1200<=v['I']['time'] for v in rows),
                 new_reject_I=sum(reject(v[m])and not reject(v['I'])for v in rows),
                 wall_mean=wall.mean().item(),high_mean=high.mean().item(),failures=json.dumps(totals,sort_keys=True)))
    contrasts=[]
    for m,k in [('late768','soft912'),('late768','hold460'),('late768','physical'),
                ('soft912','physical')]+[(a,b)for a in ROLES[2:]for b in ('I','T')]:
        primary=(m,k)==('late768','soft912')
        vals=difference(rows,m,k,primary)
        exact=paired([{z:r[z]['hit'] for z in ROLES} for r in rows],m,k)
        check(all(math.isclose(vals[q],v,rel_tol=1.e-10,abs_tol=1.e-14) for q,v in exact.items()),'paired test')
        low,high=vals.pop('paired_ci',(None,None))
        vals.pop('G_ci',None)
        if not primary:vals.pop('paired_p')
        consistent=bool(vals['net']>0 and vals['paired_p']<.05 and low>0)if primary else None
        contrasts.append(dict(plus=m,minus=k,primary=primary,ci_lo=low,ci_hi=high,
             positive_evidence=consistent,**vals,new_unsafe=sum(r[m]['violation']>r[k]['violation']for r in rows),
             new_early=sum(r[m]['time']<1200<=r[k]['time'] for r in rows),
             new_reject=sum(r[m]['reason']in ('EXECUTION_REJECTED','CERTIFICATION_REJECTED') and
                        r[k]['reason']not in ('EXECUTION_REJECTED','CERTIFICATION_REJECTED') for r in rows)))
    return table_rows,contrasts

def analyze(cache,tag,claimed):
    check(tag.startswith('p52_pilot_') and tag.isidentifier(),'pilot package')
    info=read(cache/(tag+'.json'))
    original=cache/(tag+'.tgz');path=cache/(tag+'_delivered.tar')
    check(info['stage']=='pilot' and info['key']==tag and hashed(path)==claimed and
          hashed(original)==info['tar'],'package digest')
    reg=panel54.registry();permit=panel54.conditions()
    check(permit['ok'] and read(panel54.HOME/'design.json')==reg and read(panel54.HOME/'permission.json')==permit,
          'preflight conditions')
    models=pilot54.read_models(reg)
    binding=models['physical']['binding']
    check(info['model']==digest(reg['models']),'models')
    cases=[];full=[]
    with tarfile.open(original)as src,tarfile.open(path,mode='r:')as t:
        def get(k):
            entry=t.getmember(k)
            check(entry.isfile() and entry.size<12*2**20,'only regular files')
            return t.extractfile(entry).read()
        names=t.getnames()
        check(len(set(names))==len(names) and all(p.isfile()or p.isdir() for p in t),'duplicates or links')
        check(sha(get('bundle.sha256'))==info['bundle'] and get('bundle.sha256')==src.extractfile('bundle.sha256').read()
              and get('spec52.json')==enc(reg),'manifest')
        for line in get('bundle.sha256').decode().splitlines():
            s,f=line.split('  ',1)
            check(s==sha(src.extractfile(f).read()),'changed package')
        check(src.extractfile('distill34/supplement54/permission.json').read()==enc(permit),'permission')
        done=json.loads(get('result/complete.json'))
        meta=json.loads(get('result/linux.json'))
        driver=meta['driver']['binding'];backend=meta['backend']
        check(driver['package']==info['bundle'] and [driver[k] for k in ('physics','cfg','driver','teacher','actor','opening')]==
            [binding[k] for k in ('physical','cfg','driver','teacher','model','open')],'driver')
        check(meta['workers']==48 and meta['threads']==1 and backend['mode']=='native' and
            backend['build']==json.loads(get('kernels/build.json')) and
            backend['build']['sha256']==sha(get('kernels/paired_aero.so')) and
            backend['build']['source_sha256']==binding['backend']['build']['source_sha256'] and
            backend['build']==read(D/'reports/receipt_bridge52.json')['linux']['backend']['build'],'native')
        job=get('submitted52').decode().strip()
        check(job.isdecimal()and get('started-'+job+'/exit').strip()==b'0','completed job')
        env=json.loads(get('result/machine_'+job+'.json'));log=get('result/work_'+job+'.jsonl')
        check(env['job']==job==done['job'] and env['workers']==48 and len(set(env['cpus']))>=48 and
             done['spec']==digest(reg) and done['platform']==digest(meta) and done['log']==sha(log)
             and info['total']==done['total']==3264,'job identity')
        folder='distill34/runs/extension54/'
        plan=dict(registry=digest(reg),gating=digest(permit),platform=meta,roles=ROLES)
        check(get(folder+'plan.json')==enc(plan),'wrong plan')
        uid=digest(plan)
        receipts=json.loads(get(folder+'records.json'))
        seal=dict(uid=uid,n=len(receipts),records=digest(receipts))
        check(len(receipts)==3264 and done['seals']==dict(extension54=seal) and get(folder+'seal.json')==enc(seal),'incomplete')
        rec=dict(receipts);workers=Counter()
        for n,z in enumerate(log.splitlines(),1):
            v=json.loads(z);workers[str(v.pop('worker'))]+=1
            check(v.pop('n')==n and v.pop('stamp')>=env['start'] and 0<v.pop('elapsed')<7200 and
                  rec.pop(v['key'])==v,'ledger')
        check(not rec and dict(workers)==done['workers'],'unaccounted records')
        check(sum(f.endswith('.xz')for f in names)==3264,'extra or missing files')
        for x in reg['tasks']:
            s=x['seed'];data={};trajectory={};init=None
            rec=dict(x)
            for role in ROLES:
                key=s+'_'+role
                buf=get('raw/'+uid[:20]+'/'+key+'.xz')
                obj=json.loads(lzma.decompress(buf))
                stamp,u=obj['stamp'],obj['body'];case=stamp['case']
                frozen=reg['models'].get(role)
                check(stamp==dict(uid=uid,key=key,method=role,case=case,extra=frozen) and
                      case['case_id']==x['task'] and str(case['scenario']['seed'])==s and
                      case['scenario']['level']=='L2' and case['target']['range_km']==x['target_range_km']and
                      case['target']['speed_mps']==x['target_speed_mps'],'task')
                r=u['data']['row'];ctrl=r['controller']
                facts=endpoint(r,x)
                check(receipts.pop(key)==dict(key=key,sha=sha(buf),size=len(buf),seed=s,method=role,tile=x['tile'],**facts)
                      and facts==row(u) and ctrl['morph'],'endpoint')
                if role=='T':
                    check(ctrl['teacher_sha256']==binding['teacher'] and 'policy_sha256'not in ctrl,'teacher')
                    obs=u['data']['labels'][0][0]
                else:
                    check(ctrl['policy_sha256']==binding['model'] and 'teacher_sha256'not in ctrl and not u['labels']
                          and not u['data']['labels'],'student identity')
                    if role!='I':
                        check(u['frozen_id']==frozen and u['restart_s']==0,'not frozen')
                    obs=u['decisions'][0]['obs']
                if init is None:init=case,obs
                check((case,obs)==init,'paired case')
                high=ctrl['optimization_wall_s' if role=='T' else 'inference_wall_s']
                data[role]=facts;data['wall_'+role]=r['wall_s'];data['high_'+role]=high
                trajectory[role]=u
                for q,v in facts.items():rec[role+'_'+q]=v
                rec[role+'_wall']=r['wall_s'];rec[role+'_high']=high
            for role in ROLES[2:]:
                d=first_change(trajectory['I'],trajectory[role])
                rec[role+'_first_plan']=d['plan_s']
                rec[role+'_method']=next((q['method']for q in trajectory[role]['events34']),'I')
            for role,t0 in [('soft912',912),('late768',768)]:
                d=first_change(trajectory['physical'],trajectory[role])
                check(d['plan_s'] is None or d['plan_s']>=t0,'started early')
                rec[role+'_vs_rule']=d['plan_s']
            pair=str(data['I']['hit'])+str(data['T']['hit'])
            cases.append(dict(seed=s,tile=x['tile'],pair=pair,**data));full.append(dict(rec,pair=pair))
    check(not receipts,'extra cases')
    scores,contrasts=score(cases)
    out=D/'reports/pilot54'
    table(out/'paired.csv',full);table(out/'summary.csv',scores);table(out/'contrasts.csv',contrasts)
    seal=dict(package=info,tar=claimed,registration=digest(reg),permission=permit,job=done,machine=env,
         platform=meta,analysis=sha(Path(__file__).read_bytes()),primary=contrasts[0],
         files={n:sha((out/n).read_bytes())for n in ('summary.csv','contrasts.csv','paired.csv')})
    save(out/'receipt.json',seal)
    print('PILOT54 VERIFIED',job,len(cases),[(s['role'],s['hit'],s['lost_I'],s['teacher_gap'])for s in scores])
    print(contrasts[0])

if __name__=='__main__':analyze(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
