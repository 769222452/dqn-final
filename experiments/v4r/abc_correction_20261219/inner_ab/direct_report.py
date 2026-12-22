from analyse import *
def err(a):
    if not len(a):return None
    v=np.abs(np.asarray(a)).ravel()
    assert np.isfinite(v).all()
    return dict(n=int(len(v)),mae=float(v.mean()),p95=float(np.quantile(v,.95)),rmse=float(np.sqrt((v*v).mean())),peak=float(v.max()))
def direct():
    folder=HOME/'ocp48'
    meta=read(folder/'plan.json'); done=read(folder/'done.json')
    assert sys.flags.optimize==0 and done['identity']==sha((folder/'plan.json').read_bytes()) and meta['script']==sha((HERE/'audit48.py').read_bytes())
    assert len({u['field'] for u in meta['items']})==len(done['files'])==len(meta['items'])==48
    records=[];csvs=[]
    for r in meta['items']:
        f=folder/f"point_{r['id']:02d}.json"; t=read(f)
        assert done['files'][f.name]==sha(f.read_bytes()) and done['identity']==t['identity'] and t['id']==r['id']
        assert sha((P/'v8'/'B'/(r['case_id']+'.json.gz')).read_bytes())==r['ref_sha']
        if t['status']=='SOLVED':
            assert all(t['oracle']['phases'][k]['full_plan_audit']['valid'] for k in ('pre','post'))
            assert len(t['post_oracle'])==len(t['actual_error_deg'])==6
        z={**t,'group':r['group']};records.append(z)
        d={k:r[k] for k in ['id','case_id','field','group','actual_group','pre_dist','post_dist']}
        d.update(t_s=3*r['step'],cl=r['context']['CL_des'],src=r['logged']['src'],dst=r['logged']['dst'])
        d.update({k:t.get(k) for k in ['status','stage','oracle_s','pre_proxy','pre_oracle','mach_err','same_pick','same_executed_geometry','raw_audit','corrected_audit','model_refusal','correction']})
        for k in ['actual_error_deg','raw_error_deg','corrected_error_deg']:
            d[k+'_rmse']=err(t[k])['rmse'] if k in t else None
            d[k+'_max']=err(t[k])['peak'] if k in t else None
        csvs.append(d)
    csvout(HOME/'direct48.csv',csvs)
    def calc(q):
        ok=[r for r in q if r['status']=='SOLVED']
        return dict(n=len(q),ok=len(ok),failures=dict(Counter(r['status'] for r in q if r['status']!='SOLVED')),
              pre=err([r['mach_err'] for r in q if 'mach_err' in r]),
              raw=err([r['raw_error_deg'] for r in ok if 'raw_error_deg' in r]),
              corrected=err([r['corrected_error_deg'] for r in ok if 'corrected_error_deg' in r]),
              actual=err([r['actual_error_deg'] for r in ok]),
              picked_changed=sum(not r['same_pick'] for r in q if 'same_pick' in r),geometry_changed=sum(not r['same_executed_geometry'] for r in q if 'same_executed_geometry' in r),
              corrected_pass=sum(bool(r.get('corrected_audit')) for r in ok),refusals=sum('model_refusal' in r for r in ok),
              raw_pass=sum(bool(r.get('raw_audit')) for r in ok),time_s=sum(r['oracle_s'] for r in q))
    labels={'stable':'常规保持','new_switch':'未见组合切换','locked':'过渡锁定','far':'距离最远','all':'合计'}
    res={k:calc([r for r in records if k=='all' or r['group']==k]) for k in labels}
    assert all(res[k]['n']==12 for k in list(labels)[:-1])
    (HOME/'direct48.json').write_text(json.dumps(res,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    def fmt(v):return '无解' if v is None else f'{v:.5f}'
    body=['# 当前任务状态的真实双阶段 OCP 抽查','',
          '固定种子 20261222，从本机冻结 v8 的 B 组实际执行状态中抽取 48 个不同 L2 扰动场。每个场只用一个状态。先按代理两阶段最近邻距离的较大值，从不同场中选择最大的 12 个。再从剩余各场随机抽取 12 个训练中未见的有向变构组合切换时刻、12 个过渡锁定时刻和 12 个常规保持时刻。按顺序取样，四组互斥。状态清单在真实 OCP 求解前保存，未按误差或成败补抽。','',
          '在这些状态重建原有目标升力、上一攻角、当前过渡与请求档位。使用同一套 2,091 构型、真实前段求解、原选形器及 8 秒过渡，再热启动后段求解。每段都要求原有完整时域双网格审计通过。复算代理前段输出及构型选择，并核对原记录。','',
          '|组别|双阶段通过|马赫数平均绝对误差|后段攻角 RMSE / °|后段绝对误差 P95 / °|实际目标构型变化|校正后通过审计|',
          '|---|---:|---:|---:|---:|---:|---:|']
    for k,c in labels.items():
        r=res[k]
        body.append(f"|{c}|{r['ok']}/{r['n']}|{fmt(r['pre'] and r['pre']['mae'])}|{fmt(r['raw'] and r['raw']['rmse'])}|{fmt(r['raw'] and r['raw']['p95'])}|{r['geometry_changed']}/{r['pre']['n'] if r['pre'] else 0}|{r['corrected_pass']}/{r['ok']}|")
    a=res['all']
    body+=['',f"完整求解及审计失败 {a['n']-a['ok']} 例。后段同输入时代理拒绝 {a['refusals']} 例。前段误差样本数为 {a['pre']['n'] if a['pre'] else 0}，后段误差涉及 {a['raw']['n']//6 if a['raw'] else 0} 个状态，每个状态六个连续半秒攻角。原始选形建议不同 {a['picked_changed']} 次，考虑变构锁定后的实际目标构型不同 {a['geometry_changed']} 次。",'',
          '为区分前段选形与后段预测，表中后段误差采用真实 OCP 选形和过渡状态作为共同输入，沿用历史资格检查的误差定义。另将实际飞行记录中校正过的指令与双阶段 OCP 指令比较，包含选形与校正的综合影响。','',
          f"后者的攻角均方根误差为 {fmt(a['actual'] and a['actual']['rmse'])}°，绝对误差 P95 为 {fmt(a['actual'] and a['actual']['p95'])}°。V4C 的原始代理精度参考上限为马赫数平均绝对误差 0.01、攻角 RMSE 0.5° 和绝对误差 P95 1.5°。本次为定向抽查，不重做原资格认定。",'',
          '抽样源限于冻结 v8 已经执行的状态，未覆盖被拒绝的输入、全部构型、飞行全域或新训练策略。这 48 个状态不能充当 48 次完整飞行。所有样本均为离线诊断，未纳入拟合，也没有打开新的任务测试集。','',
          '[逐状态误差](direct48.csv) · [统计](direct48.json) · [冻结抽样清单](ocp48/plan.json) · [连续状态覆盖](代理模型覆盖核查.md)']
    (HOME/'真实OCP抽查.md').write_text('\n'.join(body)+'\n',encoding='utf8')
    print(a)
if __name__=='__main__':direct()
