"""Recheck two batches. A unit is one flight run, never a solver invocation."""
from analyse import *
def tail():
    assert sys.flags.optimize==0
    old=REF/'verified_39752422'
    done=read(old/'done.json')
    def verified(p,d):
        buf=p.read_bytes()
        assert sha(buf)==d,p
        return buf
    payload=json.loads(verified(old/'receipts.json',done['files']['receipts.json']))
    rows=[]
    def add(job,group,key,wall,hit,status,attempts,pre,post,accept,committed,end,D,V,h):
        assert hit==(status=='COMPLETED_HIT') and accept==committed and wall>0
        assert (attempts>0)==(pre+post>0)
        rows.append(dict(job=job,group=group,case_id=key,wall_s=wall,hit=hit,category=status,
             attempts=attempts,pre_calls=pre,post_calls=post,accepted_steps=accept,
             t_end_s=end,target_km=D,target_mps=V,record_sha256=h))
    for path,digest in sorted(payload.items()):
        idx=json.loads(verified(old/path,digest))
        f=(old/path).with_name('flights.jsonl')
        lines=verified(f,idx['flights_sha256']).splitlines()
        assert len(lines)==len(idx['records'])
        for line,t in zip(lines,idx['records'],strict=True):
            x=json.loads(line)
            assert all(x[k]==t[k] for k in ('case_id','wall_s','hit','failure_category','record_sha256'))
            s=x['evidence_stats']
            add(39752422,str(Path(path).parent.as_posix()),x['case_id'],x['wall_s'],x['hit'],x['failure_category'],s['oracle_attempts'],
                s['oracle_solver_calls']['pre'],s['oracle_solver_calls']['post'],s['oracle_accepted'],s['channels'].get('TRUE_DUAL_OCP_ON_DEMAND',0),
                x['t_end'],x['target_range_km'],x['target_speed_mps'],x['record_sha256'])
    assert len(rows)==done['flights']==2960
    stp=read(REF/'stopped_39759874.json')
    assert stp['archive_sha256']=='0a768751adaeacc19e192a84ee4ceec759350067cf377c67594b8fae77eec51c'
    verified(REF/stp['archive'],stp['archive_sha256'])
    tab=verified(REF/'stopped_39759874.csv',stp['csv_sha256'])
    missing=[]
    for x in csv.DictReader(tab.decode('utf-8-sig').splitlines()):
        if not x['wall_s']:
            assert not x['hit']
            missing.append(x['case_id'])
            continue
        add(39759874,x['role'],x['case_id'],float(x['wall_s']),x['hit']=='True',x['failure_category'],
            int(x['oracle_attempts']),int(x['oracle_solver_calls_pre']),int(x['oracle_solver_calls_post']),int(x['oracle_accepted']),
            int(x['TRUE_DUAL_OCP_ON_DEMAND']),float(x['t_end']),float(x['target_range_km']),float(x['target_speed_mps']),x['record_sha256'])
    assert len(rows)==3318==len({(r['job'],r['group'],r['case_id']) for r in rows})
    assert len(missing)==2
    def metrics(q,ref):
        s=[z['wall_s'] for z in q]
        return dict(n=len(q),case_ids=len(set(z['case_id'] for z in q)),hits=sum(z['hit'] for z in q),
          triggered=sum(bool(z['attempts']) for z in q),attempts=sum(z['attempts'] for z in q),
          pre=sum(z['pre_calls'] for z in q),post=sum(z['post_calls'] for z in q),
          accepted_flights=sum(z['accepted_steps']>0 for z in q),accepted_steps=sum(z['accepted_steps'] for z in q),
          categories=dict(Counter(z['category'] for z in q)),seconds=sum(s),fraction=sum(s)/sum(z['wall_s'] for z in ref),
          min=min(s),median=st.median(s),max=max(s))
    groups={}
    for j in [39752422,39759874,'latest_teacher','all']:
        q=[v for v in rows if v['job']==j or j=='all' or (j=='latest_teacher' and v['group']=='teacher')]
        sel=dict(returned=q,triggered=[r for r in q if r['attempts']],no_solver=[r for r in q if not r['attempts']],
                 accepted=[r for r in q if r['accepted_steps']])
        for t in [60,120,300,500]:
            sel[f'over_{t}s']=[r for r in q if r['wall_s']>t]
        groups[str(j)]={k:metrics(v,q) for k,v in sel.items() if v}
    trigger=sorted((v for v in rows if v['attempts']),key=lambda v:-v['wall_s'])
    csvout(HOME/'ocp_triggered.csv',trigger)
    csvout(HOME/'flight_times.csv',rows)
    (HOME/'slow_cases.json').write_text(json.dumps(dict(missing=missing,groups=groups),ensure_ascii=False,indent=2),encoding='utf8')
    body=['# 备用 OCP 与耗时较长的飞行','',
      '汇总云端作业 39752422 的 2,960 架次和作业 39759874 已返回的 358 架次。每一行对应一次飞行，包含不同策略对同一任务的复测。后一个作业已取消，缺失的两架次结局未知，未计入已返回记录。','',
      '## 耗时与最终任务命中','',
      '单架次计算耗时取整次飞行的 wall_s。以下阈值为事后描述，按不同阈值分别计数，行间有重叠。','',
      '|筛选条件|架次|不同案例编号|触发 OCP 的架次|接管过的架次|最终命中|认证拒绝|实际越限|飞完未命中|占累计耗时|',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,l in [('over_60s','超过 1 分钟'),('over_120s','超过 2 分钟'),('over_300s','超过 5 分钟'),('over_500s','超过 500 秒'),('triggered','用过备用求解器'),('accepted','至少接管过一次')]:
        d=groups['all'][k];h=d['categories']
        assert sum(h.get(key,0) for key in ['COMPLETED_HIT','CERTIFICATION_REJECTED','PHYSICAL_CONSTRAINT_VIOLATION','COMPLETED_MISS'])==d['n']
        body.append(f"|{l}|{d['n']}|{d['case_ids']}|{d['triggered']}|{d['accepted_flights']}|{d['hits']}|{h.get('CERTIFICATION_REJECTED',0)}|{h.get('PHYSICAL_CONSTRAINT_VIOLATION',0)}|{h.get('COMPLETED_MISS',0)}|{d['fraction']:.1%}|")
    body+=['','## 各批次触发情况','',
         '|作业或子集|返回数|触发架次|前段调用|后段调用|接管周期|触发后最终命中|触发架次耗时中位数 / s|未触发架次耗时中位数 / s|触发架次占组内累计耗时|',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for tag,name in [('39752422','39752422'),('39759874','39759874'),('latest_teacher','其中教师组'),('all','两批合计')]:
        gg=groups[tag];d=gg['triggered']
        body.append(f"|{name}|{gg['returned']['n']}|{d['n']}|{d['pre']}|{d['post']}|{d['accepted_steps']}|{d['hits']}|{d['median']:.2f}|{gg['no_solver']['median']:.2f}|{d['fraction']:.1%}|")
    body+=['','每次备用尝试先进行前段求解，部分尝试继续进行后段求解。接管一个 3 秒周期只说明当时有可执行解。最终命中还要求全程满足约束，并在任务结束时同时满足航程和末速要求。','',
           '这两批记录中，已触发备用求解的任务全部未命中，部分任务在未触发时就已接近约束边界。按触发筛选会集中困难案例，不能据此推断 OCP 导致失败或未来没有保护作用。','',
           '累计时间是各工作进程记录的单架次耗时之和，含正常仿真和认证。记录未保留逐次求解的独立耗时。并行执行存在重叠，不能把这些架次的占比直接当作关掉备用求解后可节省的整批时间。','',
           '未返回的教师案例为 '+ '、'.join(missing)+'。','',
           '[逐架次明细](flight_times.csv) · [触发明细](ocp_triggered.csv) · [汇总](slow_cases.json)']
    (HOME/'备用求解与耗时核查.md').write_text('\n'.join(body)+'\n',encoding='utf8')
    print(groups['all']['triggered'])
if __name__=='__main__':tail()
