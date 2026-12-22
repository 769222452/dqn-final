"""Supplement: all six historical flights with actual OCP takeover; only B is re-flown."""
from inner import *
from batch import writeonce
from app import dual
from multiprocessing import get_context
import csv, tarfile
OLD=OUT.parent/'verified_39752422'
SAVE=OUT/'accepted_replay'
def inputs():
    old=raw(OLD/'identity.json')
    with tarfile.open(OUT.parent/raw(OUT.parent/'stopped_39759874.json')['archive']) as arc:
        latest=json.loads(arc.extractfile('identity.json').read())
    require(all(old[k]==latest[k] for k in ['physics','source','teacher','config']),'identity mismatch')
    require(rt==old['physics']['runtime'] and old['teacher']==ac.teacher_model()['sha256'],'runtime mismatch')
    require(not old['test_access'] and not latest['test_access'],'test access')
    done=raw(OLD/'done.json')
    require(all(sha((OLD/k).read_bytes())==v for k,v in done['files'].items()),'archive')
    co=raw(OLD/'cohorts.json')
    policies={raw(f)['sha256']:f for f in OLD.glob('*/morph/policy_v*.json')}
    items=[]
    for key,hs in sorted(raw(OLD/'receipts.json').items()):
        path=OLD/key
        require(sha(path.read_bytes())==hs,'index')
        idx=raw(path);batch=path.parent
        by=(batch/'flights.jsonl').read_bytes()
        require(sha(by)==idx['flights_sha256'],'wrong rows')
        for r in map(json.loads,by.splitlines()):
            if not r['evidence_stats']['oracle_accepted']:continue
            binding=raw(batch/'binding.json')
            require(binding['binding']==idx['binding'] and binding['morph'],'binding')
            teacher=binding['mode']=='relabel'
            if teacher:
                require(batch.name=='round_00' and binding['actor'] is None and old['teacher']==binding['teacher']==r['controller']['teacher_sha256'],'teacher')
                group=raw(batch.parent/'task_draw_00.json')['cases'];p=None
            else:
                require(binding['actor']==r['controller']['policy_sha256'] and binding['mode']=='student','student')
                group=co['dev'] if batch.name.startswith('development') else co['gates'][int(batch.name[-2:])-2]
                p=policies[binding['actor']]
                policy=raw(p)
                require(sha(pack({k:v for k,v in policy.items() if k!='sha256'}))==binding['actor'] and 'head_pair' not in policy,'policy mismatch')
            require(sha(pack(group))==binding['cases_sha256'],'different tasks')
            case=next(c for c in group if c['case_id']==r['case_id'])
            require(case['target']['range_km']==r['target_range_km'] and case['target']['speed_mps']==r['target_speed_mps'] and r['seed']==case['scenario']['seed'],'environment')
            items.append(dict(group=batch.relative_to(OLD).as_posix(),case=case,old=r,policy=None if p is None else p.relative_to(OLD).as_posix()))
    require(len(items)==6 and sum(x['old']['evidence_stats']['oracle_accepted'] for x in items)==11,'old population')
    return items
def fly_b(job):
    q,mid=job
    dest=SAVE/q['group']/(q['case']['case_id']+'.json.gz')
    if not dest.is_file():
        sim,cert=install('B')
        require(not sim.oracle_enabled and sim.post_corrector is not None and isinstance(sim.controller,SurrogateController),'B')
        policy=raw(OLD/q['policy']) if q['policy'] else None
        timer=time.perf_counter()
        env=ac.Flight(q['case'],True)
        student=dual.DualStudent if dual.is_dual(policy) else ac.Student
        actor=student(env,policy) if policy else ac.Teacher(env,ac.teacher_model())
        labels=[];plans=[]
        while not env.done:
            if not policy and env.t>=actor.next_cycle-1e-9:
                labels.append(ac._visit(env,actor,actor,initial=not labels))
            act=actor.action(env)
            if env.t%48==0:plans.append([env.t,ac._plan(actor.u,True).tolist()])
            env.step(act)
        row=flight_result(env,time.perf_counter()-timer)
        row.update(case_id=q['case']['case_id'],arm='B',policy=policy['sha256'] if policy else ac.teacher_model()['sha256'])
        d=json_value(dict(row=row,steps=env.log,execution=env.execution_log,plans=plans,labels=labels,
                 requests=actor.decision_log,case=q['case'],start_index=int(sim.start),certified_cl_values=sim.cl_actions))
        ac._check_steps(d,True,sim)
        ac._check_requests(d,True)
        validate_outcome(row,cfg=cp.CFG)
        require(not sim.oracle_enabled and not any(row['evidence_stats']['oracle_solver_calls'].values()),'unexpected OCP')
        writeonce(dest,gzip.compress(pack(dict(data=d,sha256=sha(pack(d)),identity=mid)),compresslevel=3,mtime=0))
    z=json.loads(gzip.decompress(dest.read_bytes()))
    require(z['identity']==mid and z['sha256']==sha(pack(z['data'])) and z['data']['case']==q['case'],'broken replay')
    a=q['old'];b=z['data']['row']
    require(b['policy']==a['controller'].get('policy_sha256',a['controller'].get('teacher_sha256')),'different agent')
    result=dict(group=q['group'],case_id=a['case_id'],A_accepted=a['evidence_stats']['oracle_accepted'],
        A_end=a['t_end'],B_end=b['t_end'],A_status=a['failure_category'],B_status=b['failure_category'],A_hit=a['hit'],B_hit=b['hit'],
        A_steps=a['evidence_stats']['committed_steps'],B_steps=b['evidence_stats']['committed_steps'],A_reward=a['G'],B_reward=b['G'],
        A_duration_s=a['wall_s'],B_duration_s=b['wall_s'],B_sha256=sha(dest.read_bytes()))
    return result
def main():
    tasks=inputs()
    meta=dict(version=1,script=sha(Path(__file__).read_bytes()),implementation=sha(Path(__file__).with_name('inner.py').read_bytes()),
              driver=sha(Path(__file__).with_name('batch.py').read_bytes()),old=39752422,source=raw(OLD/'identity.json')['source']['commit'],
              selection='All old cases with actual takeover; no untriggered controls. Cross-platform stress replay, no timing ratio.',tasks=tasks)
    mid=sha(pack(meta));print('Matched',len(tasks),mid,flush=True)
    if '--check-only' in sys.argv:return
    require((OUT/'paired/done.json').exists(),'wait for regular paired benchmark')
    writeonce(SAVE/'inputs.json',pack(meta))
    with ProcessPoolExecutor(max_workers=6,mp_context=get_context('spawn')) as pool:
        results=list(pool.map(fly_b,[(q,mid) for q in tasks]))
    import io
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    writeonce(OUT/'takeover_replay.csv',s.getvalue().encode('utf-8-sig'))
    for r in results:print(r['case_id'],r['A_status'],r['B_status'],r['A_steps'],r['B_steps'])
if __name__=='__main__':main()
