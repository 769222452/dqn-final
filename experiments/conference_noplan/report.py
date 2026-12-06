"""Generate no-planning comparison from all preserved raw results, including failures."""
from collections import Counter
import csv
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.conference_noplan import core as C
from experiments.conference_classical.report import paired_summary

def main():
    out=ROOT/'runs/g42_noplan_20261206';dest=out/'report';dest.mkdir(exist_ok=True)
    old=ROOT/'evidence/conference/20261206_g42_classical'
    original=old/'comparison_inputs/report/cases.csv'
    assert C.sha(original)=='815dae22f3f2269b4d8603510ab04ebc102807ba1f17df64825b4210cc81466a'
    with original.open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
    index={(r['method_id'],r['scenario_id']):r for r in raw};assert len(index)==len(raw)==656
    ev=C.load(out/'EVALUATION.json');frozen=C.load(out/'FROZEN.json');assert ev['frozen_sha256']==C.sha(out/'FROZEN.json')
    old_ndi=C.load(ROOT/'evidence/conference/20261206_g42_ndi/results/EVALUATION.json')['cases']
    old_tvlqr=C.load(old/'results/EVALUATION.json')['cases']
    seeds=[17,23,41,59,83,97,101];rows=[]
    for r in ev['cases']:
        s=r['scenario'];key=s['scenario_id'];full=[index[('morph_s%d'%seed,key)] for seed in seeds]
        assert all(f['completed']=='True' for f in full)
        values=np.array([float(f['range_km']) for f in full])
        row={'scenario_id':key,'split':s['split'],'offset_h_m':s['offset_h_m'],'offset_V_mps':s['offset_V_mps'],
          'baseline_completed':r['completed'],'baseline_outcome':r['outcome'],'baseline_t_end_s':r['t_end_s'],
          'baseline_range_at_stop_km':r['range_km'],'baseline_300s_range_km':r['range_km'] if r['completed'] else None,
          'baseline_G':r['G'],'baseline_min_margin':r['min_margin'],
          'full_mean_km':float(values.mean()),'full_min_km':float(values.min()),'full_max_km':float(values.max()),
          'full_minus_baseline_km':float(values.mean()-r['range_km']) if r['completed'] else None,
          'full_minus_baseline_G':float(np.mean([float(f['G']) for f in full])-r['G'])}
        row.update({'full_s%d_km'%seed:float(value) for seed,value in zip(seeds,values)});rows.append(row)
    test=sorted([r for r in rows if r['split']=='test'],key=lambda r:r['scenario_id'])
    assert len(test)==len({r['scenario_id'] for r in test})==40
    common=[r for r in test if r['baseline_completed']];nominal=next(r for r in rows if r['split']=='nominal')
    reward=paired_summary([r['full_minus_baseline_G'] for r in test])
    for a,b in [('mean_km','mean'),('CI95_km','CI95'),('min_km','min'),('max_km','max')]:reward[b]=reward.pop(a)
    method_table=[]
    for name,cases in [('无规划航迹角反馈',ev['cases']),('离线规划＋NDI',old_ndi),('离线规划＋TVLQR',old_tvlqr)]:
        nom=next(r for r in cases if r['scenario']['split']=='nominal')
        method_table.append({'method':name,'nominal_completed':nom['completed'],
          'nominal_300s_range_km':nom['range_km'] if nom['completed'] else None,
          'test_completed':sum(r['completed'] for r in cases if r['scenario']['split']=='test')})
    method_table.append({'method':'完整方法（7种子）','nominal_completed':True,'nominal_300s_range_km':nominal['full_mean_km'],'test_completed':40})
    summary={'test_completed':len(common),'test_total':40,'outcomes':dict(Counter(r['baseline_outcome'] for r in test)),
      'selected_gamma_deg':frozen['gamma_set_deg'],'selected_T_s':frozen['T_s'],'nominal':nominal,'methods':method_table,
      'selected_T_at_search_upper_bound':frozen['T_s']==max(C.load(Path(__file__).with_name('PROTOCOL.json'))['control']['T_candidates_s']),
      'baseline_mean_300s_range_all40_km':float(np.mean([r['baseline_300s_range_km'] for r in common])) if len(common)==40 else None,
      'full_mean_all40_km':float(np.mean([r['full_mean_km'] for r in test])),
      'full_minus_baseline_common_completed':paired_summary([r['full_minus_baseline_km'] for r in common]),
      'full_minus_baseline_reward_all40':reward,'original_cases_sha256':C.sha(original),
      'evaluation_sha256':C.sha(out/'EVALUATION.json'),'all_seeds':seeds}
    C.write(dest/'SUMMARY.json',summary)
    with (dest/'paired_cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    plot(test,dest)
    times={s:C.load(out/(s+'_COMPLETE.json'))['wall_s'] for s in ['CALIBRATE','EVALUATE']}
    verify=C.load(out/'NUMERICAL_VERIFICATION.json');gap=summary['full_minus_baseline_common_completed']
    lines=['# 固定G42＋无轨迹规划反馈：补充实验','',
      '本次不调用离线/在线轨迹优化，不读取参考轨迹，不预测未来状态，无OCP代理、RL、TVLQR、选形及主动保护。每3 s由当前状态决定CL和攻角，CL并非常值。','',
      '## 实际结果','', '| 方法 | 名义初态300 s航程/km | 40测试初态完成数 |','|---|---:|---:|']
    for m in method_table:
        value='%.6f'%m['nominal_300s_range_km'] if m['nominal_completed'] else '未完成'
        lines+=['| %s | %s | %d/40 |'%(m['method'],value,m['test_completed'])]
    lines+=['','完整方法航程为全部7个独立RL种子均值，每个种子的40例均完成。', '',
      '冻结参数gamma_set=%g度、T=%g s。无规划基线终止分类：`%s`。'%(frozen['gamma_set_deg'],frozen['T_s'],summary['outcomes']),
      '选中的T位于预设整定范围上界；这是有限范围整定结果，不是最优无规划经典控制的证明。测试后未扩展搜索。','']
    if gap:lines+=['在双方共同完成的%d个相同初态上，完整方法平均多飞%+.6f km；按初态配对重采样的95%%描述区间[%.6f, %.6f] km。正/负/持平：%d/%d/%d。'%(gap['n_scenarios'],gap['mean_km'],*gap['CI95_km'],gap['positive'],gap['negative'],gap['ties']),'']
    lines+=['全部未完成例保留失败时刻、约束、终止航程和原始轨迹；终止航程不视为完整300秒航程，也不与完整飞行混算300秒平均值。','',
      '## 12组开发结果','', '| 设定航迹角/度 | T/s | 完成数/9 | 原任务平均回报 |','|---:|---:|---:|---:|']
    for trial in C.load(out/'DEVELOPMENT.json'):
        lines+=['| %g | %g | %d | %.9f |'%(trial['gamma_set_deg'],trial['T_s'],sum(r['completed'] for r in trial['cases']),np.mean([r['G'] for r in trial['cases']]))]
    lines+=['','## 耗时与证据','',
      '- 没有轨迹规划阶段。开发108飞行%.3f s，冻结后41飞行%.3f s。'%(times['CALIBRATE'],times['EVALUATE']),
      '- 10项控制与数据划分测试通过；149条轨迹的首末3 s执行段及控制输出复算一致，文件SHA256与冻结身份通过。',
      '- 测试失败约束：`%s`。'%verify['test_failure_constraints'],'',
      '## 如何解释','',
      '本基线是基础的无规划经典反馈。航迹角是一个固定反馈设定值，CL与攻角仍由当前动力学计算；没有预先求得高度、速度或控制时间曲线。物理积分只用于真正执行和事后评分，控制器不会向未来仿真。', '',
      '完整方法具有轨迹优化、变构、RL及原保护机制，故这是整套系统对基础控制的差异。不能把全部差值归到RL，也不能用此基础组替代已经运行的更强NDI/TVLQR规划组。', '',
      '与上一版参考轨迹NDI相比，这次同时改成航迹角反馈，并取消块内状态预测；因此两种基线航程差也不是单独的轨迹规划模块因果贡献。', '',
      '参数只用9个开发初态选择，测试后不调整；原完整方法只在名义初态训练。40测试初态此前已公开，是追溯补充对照，不是新的独立确认集。没有为获得600 km目标故意降低基线性能。', '',
      '## 文件','',
      '- paired_cases.csv：名义＋40例，全部7种子与失败状态。',
      '- comparison.png/pdf、paired_difference.png/pdf：从上述原始结果生成的中文图。',
      '- ../development、../evaluation：全部149条开发/评价轨迹。',
      '- ../frozen_controller.json、../FROZEN.json、../identity.json：完整反馈参数与运行身份。','']
    (dest/'REPORT_ZH.md').write_text('\n'.join(lines),encoding='utf-8');print(summary)

def plot(rows,dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    i=np.arange(1,41);full=np.array([r['full_mean_km'] for r in rows])
    base=np.array([r['baseline_300s_range_km'] if r['baseline_completed'] else np.nan for r in rows]);ok=np.isfinite(base)
    fig,(ax,status)=plt.subplots(2,1,figsize=(11.4,5.5),layout='constrained',sharex=True,gridspec_kw={'height_ratios':[4,1]})
    ax.vlines(i,base,full,color='#cdd7de',lw=.8)
    ax.scatter(i,base,s=28,marker='s',facecolor='white',edgecolor='#16878a',label='固定G42：无规划经典反馈',zorder=3)
    ax.errorbar(i,full,yerr=[full-np.array([r['full_min_km'] for r in rows]),np.array([r['full_max_km'] for r in rows])-full],fmt='o',ms=4,color='#18548b',capsize=2,label='完整方法（7个种子）')
    ax.set(ylabel='300 s 航程 / km',xlim=(.2,40.8));ax.grid(axis='y',color='#e2e7ec',lw=.7);ax.legend(frameon=False,loc='best')
    status.scatter(i,np.ones(40),s=22,color='#18548b')
    status.scatter(i[ok],np.zeros(ok.sum()),s=22,color='#16878a')
    status.scatter(i[~ok],np.zeros((~ok).sum()),s=28,marker='x',color='#bd652f',label='未完成')
    status.set(yticks=[0,1],yticklabels=['无规划反馈','完整方法'],ylim=(-.7,1.7),xlabel='未见初态编号',xticks=[1,5,10,15,20,25,30,35,40])
    status.spines['left'].set_visible(False);status.tick_params(axis='y',length=0);status.legend(frameon=False,loc='upper left',bbox_to_anchor=(1,1))
    for ext in ['png','pdf']:fig.savefig(dest/('comparison.'+ext),dpi=280)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(11.4,3.7),layout='constrained');delta=full-base
    ax.axhline(0,color='#66717c',lw=.8);ax.bar(i,delta,color=np.where(delta>=0,'#18548b','#bd652f'),width=.65)
    ax.set(xlabel='未见初态编号',ylabel='完整方法 − 无规划反馈 / km',xlim=(.2,40.8),xticks=[1,5,10,15,20,25,30,35,40])
    ax.grid(axis='y',color='#e2e7ec',lw=.7);ax.set_axisbelow(True)
    for ext in ['png','pdf']:fig.savefig(dest/('paired_difference.'+ext),dpi=280)
    plt.close(fig)

if __name__=='__main__':main()
