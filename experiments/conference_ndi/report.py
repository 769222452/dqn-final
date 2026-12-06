"""Read raw evidence and compare NDI, the retained TVLQR, and all seven RL seeds."""
from collections import Counter
import csv
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.conference_classical import core as C
from experiments.conference_classical.report import paired_summary
from experiments.conference_ndi.run import load

def main():
    out=ROOT/'runs/g42_ndi_20261206';dest=out/'report';dest.mkdir(exist_ok=True)
    old=ROOT/'evidence/conference/20261206_g42_classical'
    original=old/'comparison_inputs/report/cases.csv'
    assert C.sha(original)=='815dae22f3f2269b4d8603510ab04ebc102807ba1f17df64825b4210cc81466a'
    with original.open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
    index={(r['method_id'],r['scenario_id']):r for r in raw};assert len(index)==len(raw)==656
    tvlqr={r['scenario']['scenario_id']:r for r in load(old/'results/EVALUATION.json')['cases']}
    evaluation=load(out/'EVALUATION.json');frozen=load(out/'FROZEN.json')
    assert evaluation['frozen_sha256']==C.sha(out/'FROZEN.json')
    seeds=[17,23,41,59,83,97,101];rows=[]
    for r in evaluation['cases']:
        s=r['scenario'];sid=s['scenario_id'];oldr=tvlqr[sid]
        full=[index[('morph_s%d'%seed,sid)] for seed in seeds]
        assert all(f['completed']=='True' for f in full)
        ranges=np.array([float(f['range_km']) for f in full])
        row={'scenario_id':sid,'split':s['split'],'offset_h_m':s['offset_h_m'],'offset_V_mps':s['offset_V_mps'],
          'ndi_completed':r['completed'],'ndi_outcome':r['outcome'],'ndi_t_end_s':r['t_end_s'],
          'ndi_range_at_stop_km':r['range_km'],'ndi_300s_range_km':r['range_km'] if r['completed'] else None,
          'ndi_G':r['G'],'ndi_min_margin':r['min_margin'],
          'tvlqr_completed':oldr['completed'],'tvlqr_outcome':oldr['outcome'],
          'tvlqr_300s_range_km':oldr['range_km'] if oldr['completed'] else None,
          'full_mean_km':float(ranges.mean()),'full_min_km':float(ranges.min()),'full_max_km':float(ranges.max()),
          'full_minus_ndi_km':float(ranges.mean()-r['range_km']) if r['completed'] else None,
          'full_minus_ndi_G':float(np.mean([float(f['G']) for f in full])-r['G'])}
        row.update({'full_s%d_km'%seed:float(value) for seed,value in zip(seeds,ranges)})
        rows.append(row)
    test=sorted([r for r in rows if r['split']=='test'],key=lambda r:r['scenario_id'])
    assert len(test)==len({r['scenario_id'] for r in test})==40
    common=[r for r in test if r['ndi_completed']]
    common_old=[r for r in common if r['tvlqr_completed']]
    reward=paired_summary([r['full_minus_ndi_G'] for r in test])
    for a,b in [('mean_km','mean'),('CI95_km','CI95'),('min_km','min'),('max_km','max')]:reward[b]=reward.pop(a)
    summary={'NDI_completed':len(common),'NDI_total':40,'NDI_outcomes':dict(Counter(r['ndi_outcome'] for r in test)),
      'TVLQR_completed':sum(r['tvlqr_completed'] for r in test),'full_completed_per_seed':40,
      'nominal':next(r for r in rows if r['split']=='nominal'),'selected_T_s':frozen['T_s'],'selected_zeta':frozen['zeta'],
      'NDI_mean_300s_range_all40_km':float(np.mean([r['ndi_300s_range_km'] for r in common])) if len(common)==40 else None,
      'full_mean_all40_km':float(np.mean([r['full_mean_km'] for r in test])),
      'full_minus_NDI_common_completed':paired_summary([r['full_minus_ndi_km'] for r in common]),
      'NDI_minus_TVLQR_common_completed':paired_summary([r['ndi_300s_range_km']-r['tvlqr_300s_range_km'] for r in common_old]),
      'full_minus_NDI_reward_all40':reward,'original_cases_sha256':C.sha(original),
      'new_evaluation_sha256':C.sha(out/'EVALUATION.json'),'all_seeds':seeds}
    C.write(dest/'SUMMARY.json',summary)
    with (dest/'paired_cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    plot(test,dest)
    development=load(out/'DEVELOPMENT.json');verification=load(out/'NUMERICAL_VERIFICATION.json')
    times={stage:load(out/(stage+'_COMPLETE.json'))['wall_s'] for stage in ['REFERENCE','CALIBRATE','EVALUATE']}
    nominal=summary['nominal'];gap=summary['full_minus_NDI_common_completed']
    lines=['# 固定G42＋离线规划＋非线性动态逆：实验结果','',
      '新增非TVLQR经典基线，沿用300 s最大航程任务、G42、原气动模型、动力学与物理限制。旧TVLQR和完整方法的全部数据不变。','',
      '## 结果','',
      '| 方法 | 名义初态航程/km | 40测试初态完成数 |','|---|---:|---:|',
      '| 固定G42＋离线规划＋NDI | %.6f | %d/40 |'%(nominal['ndi_300s_range_km'],len(common)),
      '| 固定G42＋离线规划＋TVLQR（原结果） | %.6f | %d/40 |'%(nominal['tvlqr_300s_range_km'],summary['TVLQR_completed']),
      '| 完整方法，全部7个RL种子均值 | %.6f | 各40/40 |'%nominal['full_mean_km'],'',
      'NDI冻结参数：T=%g s、zeta=%g。测试终止类型：`%s`。'%(frozen['T_s'],frozen['zeta'],summary['NDI_outcomes']),'']
    if gap:lines+=['在NDI与完整方法共同完成的%d个初态上，完整方法的平均航程增量为%+.6f km，按初态配对重采样95%%描述区间[%.6f, %.6f] km。正/负/持平为%d/%d/%d。'%(gap['n_scenarios'],gap['mean_km'],*gap['CI95_km'],gap['positive'],gap['negative'],gap['ties']),'']
    lines+=['未完成案例保留终止时间、失败约束、终止时航程及完整轨迹。没有把提前终止航程当作300 s航程；失败也未从总回报、完成率或逐案例文件中删除。', '',
      '## 全部开发结果','', '| T/s | zeta | 完成数/9 | 原任务平均回报 |','|---:|---:|---:|---:|']
    for trial in development:lines+=['| %g | %g | %d | %.9f |'%(trial['T_s'],trial['zeta'],sum(r['completed'] for r in trial['cases']),np.mean([r['G'] for r in trial['cases']]))]
    lines+=['','## 耗时与验证','',
      '- 引用既有离线参考：%.3f s；新增离线求解0次。原参考求解阶段约97 s。'%times['REFERENCE'],
      '- 开发108条飞行：%.3f s；冻结后名义＋40测试初态：%.3f s。'%(times['CALIBRATE'],times['EVALUATE']),
      '- 验证149条原始轨迹：首末执行段与冻结控制器输出复算一致，原始文件SHA256、动力学/配置身份与冻结时间顺序通过。',
      '- 失败约束分类：`%s`。'%verification['test_violation_counts'],'',
      '## 结论边界','',
      'NDI由高度/垂直速度跟踪误差和同一非线性动力学反解攻角，没有TVLQR、RL、在线优化或主动保护。幅度和变化率限制保持原值。NDI以跟踪轨迹为目标，不是鲁棒约束优化器；换用NDI不保证满足跨初态硬约束。', '',
      '完整方法保留自身保护和变构。因此完成率差与航程差是整套系统的差异，不能单独归因于RL。此次使用名义及8开发初态整定，原RL在名义初态训练；40测试初态之前已公开，是追溯补充比较。测试后没有再次调整控制器或规划参考。', '',
      '保留更强或更弱的所有旧基线，不按预期600 km结果挑选。物理图来自paired_cases.csv；三方法对照同时绘制完成状态，提前终止点不伪装成全程航程。','',
      '## 文件','',
      '- SUMMARY.json、paired_cases.csv：汇总与全部41初态、7种子配对值。',
      '- comparison.png/pdf、paired_difference.png/pdf：中文科学图。',
      '- ../development、../evaluation：所有149条完整或提前终止轨迹与失败记录。',
      '- ../FROZEN.json、../frozen_tracker.npz、../identity.json：冻结控制器和运行身份。','']
    (dest/'REPORT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
    print(summary)

def plot(rows,dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    i=np.arange(1,41);full=np.array([r['full_mean_km'] for r in rows])
    ndi=np.array([r['ndi_300s_range_km'] if r['ndi_completed'] else np.nan for r in rows])
    tv=np.array([r['tvlqr_300s_range_km'] if r['tvlqr_completed'] else np.nan for r in rows])
    fig,(ax,status)=plt.subplots(2,1,figsize=(11.4,6),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[4,1.2]})
    ax.errorbar(i,full,yerr=[full-np.array([r['full_min_km'] for r in rows]),np.array([r['full_max_km'] for r in rows])-full],
                fmt='o',ms=4,color='#18548b',capsize=2,label='完整方法（7个种子）')
    ax.scatter(i,ndi,s=27,marker='s',facecolor='white',edgecolor='#16878a',label='固定 G42：离线规划＋NDI',zorder=3)
    ax.scatter(i,tv,s=24,marker='^',facecolor='white',edgecolor='#8a7c68',label='固定 G42：离线规划＋TVLQR',zorder=2)
    ax.set(ylabel='300 s 航程 / km',xlim=(.2,40.8));ax.grid(axis='y',color='#e2e7ec',lw=.7)
    ax.legend(frameon=False,loc='best',ncol=2,fontsize=9)
    for level,values,color in [(2,full,'#18548b'),(1,ndi,'#16878a'),(0,tv,'#8a7c68')]:
        ok=np.isfinite(values);status.scatter(i[ok],np.full(ok.sum(),level),s=22,color=color)
        status.scatter(i[~ok],np.full((~ok).sum(),level),s=28,marker='x',color='#bd652f')
    status.scatter([],[],s=28,marker='x',color='#bd652f',label='未完成')
    status.set(yticks=[0,1,2],yticklabels=['TVLQR','NDI','完整方法'],ylim=(-.7,2.7),
               xlabel='未见初态编号',xticks=[1,5,10,15,20,25,30,35,40])
    status.spines['left'].set_visible(False);status.tick_params(axis='y',length=0);status.legend(frameon=False,loc='upper left',bbox_to_anchor=(1,1))
    for ext in ['png','pdf']:fig.savefig(dest/('comparison.'+ext),dpi=280)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(11.4,3.7),layout='constrained');delta=full-ndi
    ax.axhline(0,color='#66717c',lw=.8);ax.bar(i,delta,color=np.where(delta>=0,'#18548b','#bd652f'),width=.65)
    ax.set(xlabel='未见初态编号',ylabel='完整方法 − NDI / km',xlim=(.2,40.8),xticks=[1,5,10,15,20,25,30,35,40])
    ax.grid(axis='y',color='#e2e7ec',lw=.7);ax.set_axisbelow(True)
    for ext in ['png','pdf']:fig.savefig(dest/('paired_difference.'+ext),dpi=280)
    plt.close(fig)

if __name__=='__main__':main()
