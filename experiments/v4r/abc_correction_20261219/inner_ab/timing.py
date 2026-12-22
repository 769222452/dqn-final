"""Like-for-like timing on one workstation and matched closed-loop runs."""
from analyse import *
def timing():
    s=read(HOME/'summary.json')
    assert sys.flags.optimize==0 and s['n_local']==402
    rows=list(csv.DictReader((HOME/'paired_results.csv').open(encoding='utf-8-sig')))
    db={(x['actor'],x['arm'],x['case_id']):x for x in rows}
    assert len(rows)==len(db)==534
    v=s['v8'];g=v['groups']
    check=list(csv.DictReader((HOME/'transfer_check.csv').open(encoding='utf-8-sig')))
    rr=[x for x in check if x['role']=='v8']
    assert len(rr)==120
    def ss(a):
        return {k:q for (r,t,k),q in db.items() if r=='v8' and a==t}
    times={};deltas=[]
    for a,b in [('local_A','B'),('B','C'),('B','D'),('C','D')]:
        x,y=ss(a),ss(b);keys=sorted(set(x)&set(y))
        assert len(keys)==(6 if a=='local_A' else 120)
        assert all(x[k]['scenario']==y[k]['scenario'] and x[k]['target_key']==y[k]['target_key'] for k in keys)
        t=np.array([[float(z[k]['wall_s']) for z in (x,y)] for k in keys])
        assert np.isfinite(t).all() and (t>0).all()
        delta=t[:,0]-t[:,1];vals=t.sum(0);save=100*(1-vals[1]/vals[0])
        full=np.array([all(z[k]['failure_category'].startswith('COMPLETED_') for z in (x,y)) for k in keys])
        common=t[full].sum(0)
        u=dict(n=len(keys),ref=a,alt=b,avg=t.mean(0).tolist(),median=np.median(t,0).tolist(),p95=np.quantile(t,.95,0).tolist(),mean_saved_s=float(delta.mean()),sum_saved_s=float(delta.sum()),median_saved_s=float(np.median(delta)),saved_pct=float(save),faster=int((delta>0).sum()),both_completed=int(full.sum()),completed_saved_pct=float(100*(1-common[1]/common[0])),same_status=sum(x[k]['failure_category']==y[k]['failure_category'] for k in keys),same_end=sum(max(abs(float(x[k][f])-float(y[k][f])) for f in ['V_end','range_km'])<=1e-6 for k in keys))
        if a!='local_A':
            blocks=defaultdict(list)
            for k,tt,ds in zip(keys,t,delta):
                blocks[x[k]['scenario']].append(tt)
                deltas.append(dict(case_id=k,scenario=x[k]['scenario'],reference=a,alternative=b,ref_s=tt[0],alt_s=tt[1],saved_s=ds,reference_outcome=x[k]['failure_category'],alternative_outcome=y[k]['failure_category']))
            assert len(blocks)==60 and all(len(q)==2 for q in blocks.values())
            block=np.array(list(blocks.values())).sum(axis=1)
            rng=np.random.default_rng(20261222)
            z=block[rng.integers(0,len(block),size=(10000,len(block)))].sum(axis=1)
            u['time_ci95_pct']=np.quantile(100*(1-z[:,1]/z[:,0]),[.025,.975]).tolist()
        times[b+'-'+a]=u
    csvout(HOME/'timing_pairs.csv',deltas)
    (HOME/'timing.json').write_text(json.dumps(times,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    body=['# 普通任务的速度与命中率','',
          '同一台 Windows 机器、六个单线程工作进程，按任务交错运行。对照固定 v8 高层策略，只更换内层执行方法。各组同一目标与扰动一一配对，时间包含仿真、认证和记录钩子，排除核心实例构造与压缩写出。单例计算耗时与 1,200 秒的仿真任务时长是两个不同量。','',
          '## 120 例同机计时','',
          '|内层方法|命中|实际越限|认证拒绝|计算均值 / s|中位数 / s|P95 / s|总计 / 工作分钟|',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a,n in [('B','B 代理＋校正'),('C','C 物理反解＋校正'),('D','D 物理反解')]:
        q=g[a];hist=q['statuses']
        body.append(f"|{n}|{q['hits']}/120|{hist.get('PHYSICAL_CONSTRAINT_VIOLATION',0)}|{hist.get('CERTIFICATION_REJECTED',0)}|{q['wall_sum']/120:.2f}|{q['p50']:.2f}|{q['p95']:.2f}|{q['wall_sum']/60:.2f}|")
    body+=['',f"原方法 A 的 120 例来自云端，命中 {g['A']['hits']}/120。48,000 个控制周期中真实备用求解调用 {g['A']['solver_calls']} 次。A 和 B 逐例结局相同的有 {sum(q['same_category']=='True' for q in rr)}/120，执行序列中构型端点、档位和认证升力索引相同的有 {sum(q['same_execution']=='True' for q in rr)}/120。两平台的计算秒数不能直接相除。",'',
            '|变化|每例平均省时 / s|累计省时比例|配对重采样 95% 区间|更快架次|两边都飞完时的省时比例|净命中变化|命中率差 95% 区间（百分点）|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in ['C-B','D-B','D-C']:
        u=times[k];p=v['pairs'][k];lo,hi=u['time_ci95_pct'];c,d=p['ci95_pp']
        body.append(f"|{u['ref']} → {u['alt']}|{u['mean_saved_s']:+.2f}|{u['saved_pct']:+.2f}%|[{lo:+.2f}%, {hi:+.2f}%]|{u['faster']}/120|{u['completed_saved_pct']:+.2f}%（{u['both_completed']} 对）|{p['gained']-p['lost']:+d}（增 {p['gained']}，失 {p['lost']}）|[{c:+.2f}, {d:+.2f}]|")
    x=times['B-local_A']
    body+=['',f"另有 6 条相同输入在本机对照 A、B，命中或失败分类一致 {x['same_status']}/6，航程和末速均在 10⁻⁶ 各自单位内一致 {x['same_end']}/6。A、B 单例均值分别为 {x['avg'][0]:.2f} 和 {x['avg'][1]:.2f} 秒。样本量小，且包含预热，两者的时间差不能用于推算关闭 OCP 的收益。",
           '','省时比例按同机配对的累计单例计算秒数相除，正数表示减少。只对两边都飞完的记录再算一遍，避免把提前失败视为提速。以同一扰动场的两个任务为单位重采样 10,000 次，随机种子 20261222。区间描述场景抽样波动，不覆盖操作系统负载、跨机器差异、重复训练或重新选目标的影响。未预设非劣效界值，不能据此宣布两套方法等效。','',
           '## 如何判断是否值得替换','',
           '关闭备用 OCP 主要影响触发求解的少数任务。没有触发时，代理、选形、校正、独立审核与动力学积分仍然执行。对已触发的任务，保留无可行方案时的认证拒绝，不能跳过审计强行执行。','',
           '物理反解仍保留高层策略、2,091 构型和 8 秒过渡。即使关掉内层代理和校正，逐步反解、选形、审计、积分仍有计算成本。不同内层控制会改变后续状态和高层动作，配对结果衡量整条闭环飞行。','',
           '[云端慢任务逐例核查](备用求解与耗时核查.md) · [完整控制对照](内层控制对照报告.md) · [配对计时 CSV](timing_pairs.csv) · [时间统计 JSON](timing.json)']
    (HOME/'普通任务计时.md').write_text('\n'.join(body)+'\n',encoding='utf8')
    for k,u in times.items():print(k,u['n'],u['avg'],u['saved_pct'],u.get('time_ci95_pct'))
if __name__=='__main__':timing()
