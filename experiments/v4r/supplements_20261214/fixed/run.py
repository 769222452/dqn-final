"""Independent seed 17 training + strong fixed PC on the original paired development cohort."""
from fit import *
import argparse,csv

def digest_case_files(root,names):
    for name in names:
        for r in read(root/name/'index.json')['records']:
            p=root/name/'records'/(r['case_id']+'.json.gz')
            check(file_sha256(p)==r['record_sha256'],'archived flight changed '+str(p))
def time_csv(root,history):
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,fieldnames=list(history[0]))
    w.writeheader()
    for r in history:
        w.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,dict) else v for k,v in r.items()})
    atom(root/'generation_history.csv',stream.getvalue().encode('utf-8-sig'),True)
def check_stop(root):
    if (root.parent/'STOP').exists():raise RuntimeError('manual stop marker')
def finalize(root,meta,history,pcrows,dev,stop):
    exid=meta['id']
    check(identity()['id']==exid,'source drift')
    best=choose(history)
    n=best['generation']
    selected=model_path(root,n)
    policy=load_fixed(selected,exid,inputs(root,exid,n))
    check(file_sha256(selected)==best['file_sha256'] and policy['sha256']==best['model_sha256'],'winner changed')
    frozen=dict(seed=SEED,selected_generation=n,file=selected.name,sha256=best['file_sha256'],
          development_hits=best['development_hits'],development_mean_G=best['development_mean_G'],experiment=exid,
          rule='max development hits, then mean G, then earliest',test_used=False,geometry=LOCK)
    save(root/'model_selection.json',frozen)
    best_rows=read_rows(root,dname(n),NET,dev,exid,policy)
    joined=summarize(pcrows+best_rows,[PC,NET],dev)
    save(root/'paired_development.json',joined)
    metrics=joined['summary']['methods'];a=metrics[PC];b=metrics[NET];p=joined['summary']['paired'][0]
    check(b['hits']==best['development_hits'] and len(pcrows)==len(best_rows)==800,'best cohort mismatch')
    digest_case_files(root,['pc_dev']+[rname(i) for i in range(len(history))]+[dname(i+1) for i in range(len(history))])
    def line(label,u):
        by=u['by_stratum']
        return (f"|{label}|{u['hits']}/800|{u['hit_rate']:.2%}|{by['F'][0]}/400|{by['M'][0]}/400|"
                f"{u['mean_G']:.5f}|{u['failure_categories'].get('CERTIFICATION_REJECTED',0)}|"
                f"{u['physical_violations']}|{u['total_failures']}|{u['mean_switches']}|")
    report=['# 固定构型单种子开发集对照','',
      f"固定构型 {LOCK}，拟合种子 17。训练运行 {len(history)} 代，停止状态为 {stop['status']}。开发集选中第 {n} 代。",
      '','|方法|命中|命中率|F 类|M 类|平均回报|认证拒绝|物理越限|执行失败合计|平均切换|',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
      line('固定强 PC',a),line('固定学生',b),'',
      f"学生相对强 PC 新增 {len(p['rescued'])} 例命中，失去 {len(p['lost'])} 例。配对命中率差为 {100*p['mean_hit_difference']:.3f} 个百分点。按 400 个完整场景重采样的 95% 区间为 [{p['hit_95pct'][0]*100:.3f}, {p['hit_95pct'][1]*100:.3f}] 个百分点。",
      '', '本次选择和比较使用同一开发集。该区间只描述样本中的配对差异，未校正选模偏差。单种子结果不代表独立泛化。完整飞行未命中与执行失败分别计数，所有案例都在分母内。',
      '', '沿用原双头网络和收敛规则。后三个变构输出在部署前强制置零，教师、学生、预测与真实执行均锁形。额外列出前三个有效输出上的策略差异。教师沿用历史阻力残差模型，在固定构型下不重新拟合。经验稳定不证明数学收敛。',
      '', '各代原始记录在 round_XX、development_vXX 目录，强 PC 在 pc_dev 目录。各阶段 index.json 含完整分组、误差与失败，records 保存逐步轨迹。']
    atom(root/'report_ZH.md',('\n'.join(report)+'\n').encode())
    check(identity()['id']==exid,'end identity')
    files={x.name:file_sha256(x) for x in root.iterdir() if x.is_file() and x.name not in ['done.json','events.jsonl','progress.json','failure.json']}
    save(root/'done.json',dict(status='COMPLETE',experiment=exid,seed=SEED,stop=stop['status'],
        selected=n,generations=len(history),pc_hits=a['hits'],student_hits=b['hits'],per_method=800,files=files))
    progress(root,'COMPLETE',pc_hits=a['hits'],student_hits=b['hits'],selected=n,stop=stop['status'])
def run(root,meta):
    check(not (root/'done.json').exists() and not (root/'failure.json').exists(),'previous completion/error, inspect first')
    check_stop(root)
    check(not root.exists() or (root/'identity.json').exists(),'unbound prior output')
    save(root/'identity.json',meta)
    exid=meta['id']; train=cases('train');dev=cases('dev')
    agg=Aggregate();hist=[];prior=None;pcrows=None
    progress(root,'initialized',experiment=exid,workers=P['workers'],seed=SEED)
    for i in range(P['maximum_generations']):
        check_stop(root)
        n=i+1
        specs=[(rname(i),LABEL,train)]
        if not i:specs.append(('pc_dev',PC,dev))
        missing=[x for x in specs if not (root/x[0]/'index.json').exists()]
        if missing:
            check(not model_path(root,n).exists(),'missing collection before existing model')
            batch(root,exid,missing,prior,P['workers'])
        rows=read_rows(root,rname(i),LABEL,train,exid,prior)
        if not i:
            pcrows=read_rows(root,'pc_dev',PC,dev,exid)
            progress(root,'paired_baseline_ready',pc_hits=sum(r['hit'] for r in pcrows),teacher_hits=sum(r['hit'] for r in rows))
        agg.add(root,i,rows,train)
        check_stop(root)
        tick=time.perf_counter()
        model,cnts=agg.fit(root,exid,n)
        progress(root,'fit_loaded',generation=n,elapsed_s=time.perf_counter()-tick,counts=cnts)
        if not (root/dname(n)/'index.json').exists():
            batch(root,exid,[(dname(n),NET,dev)],model,P['workers'])
        evalrows=read_rows(root,dname(n),NET,dev,exid,model)
        row=metrics(root,exid,agg,i,prior,model,cnts,rows,evalrows)
        hist.append(row)
        save(root/('generation_%02d.json'%n),row)
        time_csv(root,hist)
        stop=decision(hist)
        save(root/'convergence.json',stop,True)
        progress(root,'generation_complete',generation=n,hits=row['development_hits'],cases=len(dev),pc_hits=sum(r['hit'] for r in pcrows),
                 best=choose(hist)['generation'],status=stop['status'],streak=stop['stable_window_streak'])
        if stop['status'] in ('EMPIRICALLY_STABLE','MAX_GENERATIONS_REACHED'):
            finalize(root,meta,hist,pcrows,dev,stop);return
        prior=model
    raise RuntimeError('invalid stopping state')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    meta=identity()
    print('FIXED_IDENTITY',meta['id'],meta['commit'],meta['cohorts'],flush=True)
    if not args.run:return
    check(os.environ['SLURM_CPUS_PER_TASK']=='48' and len(os.sched_getaffinity(0))>=P['workers'],'allocation mismatch')
    check(HERE.parent==Path(os.environ['FIXED_OPS']).resolve(),'wrong deployment')
    check((HERE.parent/'expected.id').read_text().strip()==meta['id'],'deployment mismatch')
    root=HERE.parent/'results'
    try:
        run(root,meta)
    except BaseException:
        err=HERE.parent/('error-'+os.environ['SLURM_JOB_ID']+'.json')
        save(err,dict(time=utc(),exception=traceback.format_exc()))
        raise
if __name__=='__main__':main()
