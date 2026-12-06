"""Read all raw cases, retain failures, and separate whole-method and module claims."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from experiments.conference_modules.run import EVIDENCE, OUT, SEEDS, load, sha256, write_json
from experiments.conference_classical.report import paired_summary
DEST=EVIDENCE/'report'

def table(path,rows):
    if not rows: raise ValueError('Empty table: '+str(path))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def safe_distance(case):
    return case['range_km'] if case['completed'] and abs(case['t_end_s']-300)<1e-6 else None

def index_unique(rows):
    index={(r['method_id'],r['scenario_id']):r for r in rows}
    if len(index)!=len(rows): raise ValueError('Duplicate method/scenario')
    return index

def read_existing():
    path=ROOT/'evidence/conference/20261206_g42_classical/comparison_inputs/report/cases.csv'
    assert sha256(path)=='815dae22f3f2269b4d8603510ab04ebc102807ba1f17df64825b4210cc81466a'
    with path.open(encoding='utf-8-sig') as f: raw=list(csv.DictReader(f))
    ix=index_unique(raw);assert len(ix)==656
    baseline=ROOT/'evidence/conference/20261206_g42_noplan/results'
    evaluation=load(baseline/'EVALUATION.json');frozen=load(baseline/'FROZEN.json')
    assert evaluation['frozen_sha256']==sha256(baseline/'FROZEN.json')
    assert frozen['controller_sha256']==sha256(baseline/'frozen_controller.json')
    assert frozen['identity_sha256']==sha256(baseline/'identity.json')
    feedback=evaluation['cases']
    for case in feedback:
        directory=baseline/'evaluation'/case['scenario']['scenario_id']
        assert load(directory/'summary.json')==case
        assert sha256(directory/'trajectory.npz')==case['trajectory_sha256']
    scenarios=sorted([r['scenario_id'] for r in raw if r['method_id']=='morph_constant' and r['split']=='test'])
    assert len(scenarios)==40
    per_seed=[];per_state=[]
    for scenario in ['nominal']+scenarios:
        fb=next(r for r in feedback if r['scenario']['scenario_id']==scenario)
        all_m=[];all_f=[];all_rl=[]
        for seed in SEEDS:
            m,f=(ix[(name+f'_s{seed}',scenario)] for name in ['morph','fixed'])
            for key in ['offset_h_m','offset_V_mps']:
                assert float(m[key])==float(f[key])==float(fb['scenario'][key])
            assert m['completed']==f['completed']=='True'
            assert f['fixed_geometry_verified']=='True' and int(f['geometry_changes'])==0
            dist,fixed=float(m['range_km']),float(f['range_km'])
            mc,fc=(float(ix[(name+'_constant',scenario)]['range_km']) for name in ['morph','fixed'])
            per_seed.append({'scenario_id':scenario,'split':'nominal' if scenario=='nominal' else 'test','seed':seed,
                'offset_h_m':m['offset_h_m'],'offset_V_mps':m['offset_V_mps'],
                'full_300s_km':dist,'fixed_RL_300s_km':fixed,'morph_constant_300s_km':mc,'fixed_constant_300s_km':fc,
                'morphing_gain_km':dist-fixed,'RL_gain_matched_km':dist-mc,
                'full_geometry_changes':int(m['geometry_changes']),'fixed_geometry_changes':int(f['geometry_changes']),
                'feedback_completed':fb['completed'],'feedback_outcome':fb['outcome'],
                'feedback_t_end_s':fb['t_end_s'],'feedback_range_at_stop_km':fb['range_km'],
                'feedback_300s_km':safe_distance(fb),
                'full_minus_feedback_km':dist-fb['range_km'] if safe_distance(fb) is not None else None,
                'full_G':float(m['G']),'feedback_G':fb['G'],'full_minus_feedback_G':float(m['G'])-fb['G']})
            all_m.append(dist);all_f.append(fixed);all_rl.append(dist-mc)
        per_state.append({'scenario_id':scenario,'split':'nominal' if scenario=='nominal' else 'test',
            'full_mean_km':float(np.mean(all_m)),'full_min_km':min(all_m),'full_max_km':max(all_m),
            'fixed_RL_mean_km':float(np.mean(all_f)),
            'morphing_gain_mean_km':float(np.mean(np.array(all_m)-all_f)),
            'morphing_gain_min_km':float(min(np.array(all_m)-all_f)),
            'morphing_gain_max_km':float(max(np.array(all_m)-all_f)),
            'RL_gain_mean_km':float(np.mean(all_rl)),'RL_gain_min_km':min(all_rl),'RL_gain_max_km':max(all_rl),
            'nonlearning_morph_gain_km':mc-fc,
            'feedback_completed':fb['completed'],'feedback_outcome':fb['outcome'],
            'feedback_300s_km':safe_distance(fb),
            'full_minus_feedback_km':float(np.mean(all_m)-fb['range_km']) if safe_distance(fb) is not None else None})
    return per_seed,per_state,raw

def runtime_diagnostics(folder):
    rows=[json.loads(x) for x in (folder/'run/steps.jsonl').read_text(encoding='utf-8').splitlines()]
    info=[r['info'] for r in rows]
    events=[load(p) for p in (folder/'run/oracle').glob('*/event.json')]
    proofs=[load(p) for p in (folder/'run/proofs').glob('*.json')]
    return {'executed_steps':len(rows),
        'primary':load(folder/'identity.json')['primary_controller'],
        'channels':dict(Counter(r['channel'] for r in info)),
        'emergency_OCP_executed_steps':sum(r['channel']=='TRUE_DUAL_OCP_ON_DEMAND' for r in info),
        'emergency_OCP_attempt_records':len(events),
        'post_correction_statuses':dict(Counter(r.get('post_correction',{}).get('status','ABSENT') for r in info)),
        'lookahead_statuses':dict(Counter(r.get('lookahead',{}).get('status','ABSENT') for r in info)),
        'lookahead_budget_exceeded_executed':sum(bool(r.get('lookahead',{}).get('budget_exceeded')) for r in info),
        'requested_action_overrides':sum(r['requested_action']!=r['action'] for r in rows),
        'certificate_statuses':dict(Counter(r['status'] for r in proofs)),
        'certificate_failure_reasons':dict(Counter(r['failure']['reason'] for r in proofs if r.get('failure'))),
        'primary_controls_changed_by_safety_steps':int(sum(np.max(np.abs(np.array(r['network_alpha_rad'])-r['plant']['alpha']))>1e-10 for r in info if 'network_alpha_rad' in r)),
        'min_execution_audit_margin':min(r['execution_audit_min_margin'] for r in info) if info else None}

def load_ablation(raw):
    complete=load(OUT/'COMPLETE.json');assert complete['expected']==len(complete['cases'])==14
    rows=[];details={};ix=index_unique(raw)
    for seed in SEEDS:
        cases={label:load(OUT/label/f's{seed}'/'summary.json') for label in ['full','ablated']}
        full,ab=cases['full'],cases['ablated']
        row={'seed':seed}
        for label,c in cases.items():
            folder=OUT/label/f's{seed}';receipt=load(folder/'COMPLETE.json')
            assert receipt['summary_sha256']==sha256(folder/'summary.json')
            assert receipt['steps_sha256']==sha256(folder/'run/steps.jsonl')
            diag=runtime_diagnostics(folder);details[f'{label}_s{seed}']=diag
            row.update({label+'_completed':c['completed'],label+'_outcome':c['category'],
                label+'_t_end_s':c['t_end_s'],label+'_300s_km':safe_distance(c),label+'_G':c['G'],
                label+'_range_at_stop_km':c['range_km'],label+'_wall_s':c['wall_s'],
                label+'_geometry_changes':c['geometry_changes'],
                label+'_physical_violations':c['physical_violation_records'],
                label+'_emergency_OCP_executed':diag['emergency_OCP_executed_steps'],
                label+'_safety_changed_steps':diag['primary_controls_changed_by_safety_steps']})
        row['full_minus_ablated_km']=full['range_km']-ab['range_km'] if safe_distance(full) is not None and safe_distance(ab) is not None else None
        row['full_minus_ablated_G']=full['G']-ab['G']
        row['local_full_minus_original_m']=(full['range_km']-float(ix[(f'morph_s{seed}','nominal')]['range_km']))*1000
        rows.append(row)
    write_json(DEST/'execution_diagnostics.json',details)
    return rows

def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    plt.rcParams.update({'font.family':FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name(),
        'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.7,'pdf.fonttype':42,'savefig.facecolor':'white'})
    return plt

def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(DEST/(name+'.'+ext),dpi=300,bbox_inches='tight')

def trajectory_plot():
    """Seed 17 was specified before the batch, not selected for a favorable effect."""
    plt=style();fig,axes=plt.subplots(2,2,figsize=(10.6,6),layout='constrained');export=[]
    for label,color,legend in [('full','#21588C','完整执行层'),('ablated','#208B8C','常规规划消融')]:
        rows=[json.loads(x) for x in (OUT/label/'s17/run/steps.jsonl').read_text().splitlines()]
        ts=[];xs=[];qs=[]
        for r in rows:
            info=r['info']
            for j in range(6):
                t=info['t_start_s']+(j+1)*.5;x=info['plant']['x'][j];q=info['plant']['q_end'][j]
                ts.append(t);xs.append(x);qs.append(q)
                export.append({'method':label,'seed':17,'t_s':t,'h_m':x[0],'V_mps':x[1],'gamma_rad':x[2],
                    's_m':x[3],'q_Pa':q[0],'heat_Wm2':q[1],'n_g':q[2],'Mach':q[3],'CL':q[4],'CD':q[5],
                    'alpha_rad':info['plant']['alpha'][j],'CL_requested':info['CL_raw'],
                    'source_geometry':info['source_geometry'],'target_geometry':info['target_geometry']})
        xs=np.array(xs);qs=np.array(qs)
        for ax,y,ylabel in zip(axes.flat,[xs[:,0]/1000,xs[:,1],qs[:,4],qs[:,0]/1000],
                ['高度 / km','速度 / (m/s)','实际升力系数','动压 / kPa']):
            ax.plot(ts,y,color=color,lw=1.5,label=legend);ax.set(xlabel='时间 / s',ylabel=ylabel,xlim=(0,300))
            ax.grid(color='#e0e6ec',lw=.6)
    axes[1,1].axhline(80,color='#BA653C',ls='--',lw=1,label='动压上限')
    axes[0,0].legend(frameon=False);axes[1,1].legend(frameon=False)
    table(DEST/'seed17_trajectory.csv',export);save(fig,'05_seed17_trajectory');plt.close(fig)

def plots(ablation,states,seed_rows):
    plt=style();blue='#21588C';teal='#208B8C';orange='#BA653C';gray='#DDE4EA'
    test=[r for r in states if r['split']=='test'];i=np.arange(1,41)
    if ablation:
        fig,(ax,diff)=plt.subplots(1,2,figsize=(10.8,3.7),layout='constrained',gridspec_kw={'width_ratios':[1,1.1]})
        for key,label,color,marker in [('full','完整执行层',blue,'o'),('ablated','常规规划消融',teal,'s')]:
            y=[r[key+'_300s_km'] if r[key+'_completed'] else np.nan for r in ablation]
            ax.plot(range(7),y,marker=marker,color=color,lw=1.1,label=label)
        ax.set(xticks=range(7),xticklabels=SEEDS,xlabel='冻结策略种子',ylabel='名义初态 300 s 航程 / km');ax.legend(frameon=False)
        diff.bar(range(7),[r['full_minus_ablated_km'] if r['full_minus_ablated_km'] is not None else np.nan for r in ablation],color=blue,width=.62)
        diff.axhline(0,color='#6A7680',lw=.7);diff.set(xticks=range(7),xticklabels=SEEDS,xlabel='冻结策略种子',ylabel='完整 − 消融 / km')
        for a in [ax,diff]:a.grid(axis='y',color=gray,lw=.6);a.set_axisbelow(True)
        save(fig,'01_trajectory_execution_ablation');plt.close(fig)
    fig,(ax,status)=plt.subplots(2,1,figsize=(11,5.1),layout='constrained',sharex=True,gridspec_kw={'height_ratios':[4,1]})
    mean=np.array([r['full_mean_km'] for r in test]);lo=np.array([r['full_min_km'] for r in test]);hi=np.array([r['full_max_km'] for r in test])
    base=np.array([r['feedback_300s_km'] if r['feedback_completed'] else np.nan for r in test]);ok=np.isfinite(base)
    ax.vlines(i,base,mean,color=gray,lw=.8)
    ax.errorbar(i,mean,yerr=[mean-lo,hi-mean],fmt='o',ms=4,color=blue,capsize=2,label='完整方法（7种子均值与范围）')
    ax.scatter(i,base,s=24,marker='s',facecolor='white',edgecolor=teal,label='固定G42＋航迹角反馈',zorder=3)
    ax.set(ylabel='300 s 航程 / km',xlim=(.2,40.8));ax.grid(axis='y',color=gray,lw=.6);ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(0,1.01),ncol=2)
    status.scatter(i,np.ones(40),s=20,color=blue);status.scatter(i[ok],np.zeros(sum(ok)),s=20,color=teal)
    status.scatter(i[~ok],np.zeros(sum(~ok)),s=26,marker='x',color=orange,label='未完成')
    status.set(yticks=[0,1],yticklabels=['航迹角反馈','完整方法'],ylim=(-.7,1.7),xlabel='未见初态编号',xticks=[1,5,10,15,20,25,30,35,40])
    status.spines['left'].set_visible(False);status.tick_params(axis='y',length=0);status.legend(frameon=False,loc='center left',bbox_to_anchor=(1.01,.5))
    save(fig,'02_cross_initial_generalization');plt.close(fig)
    for name,key,ylabel in [('03_morphing_contribution','morphing_gain','允许变构 − 固定G42 / km'),('04_RL_matched_contribution','RL_gain','RL − 常值CL（同执行层、均允许变构）/ m')]:
        scale=1000 if key=='RL_gain' else 1
        m=np.array([r[key+'_mean_km'] for r in test])*scale
        low=np.array([r[key+'_min_km'] for r in test])*scale;high=np.array([r[key+'_max_km'] for r in test])*scale
        fig,ax=plt.subplots(figsize=(11,3.6),layout='constrained')
        ax.axhline(0,color='#6A7680',lw=.8)
        ax.errorbar(i,m,yerr=[m-low,high-m],fmt='o',ms=4,color=blue,ecolor=teal,capsize=2,label='7种子配对差值：均值与范围')
        ax.set(xlabel='未见初态编号',ylabel=ylabel,xlim=(.2,40.8),xticks=[1,5,10,15,20,25,30,35,40]);ax.grid(axis='y',color=gray,lw=.6)
        ax.legend(frameon=False,loc='best');save(fig,name);plt.close(fig)

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    provenance=[ROOT/'evidence/conference/20261206_g42_classical/comparison_inputs/report/cases.csv',
        ROOT/'experiments/conference_300s_g42/scenarios.json',
        ROOT/'evidence/conference/20261206_g42_noplan/results/EVALUATION.json',
        ROOT/'evidence/conference/20261206_g42_noplan/results/FROZEN.json',
        ROOT/'evidence/conference/20261206_g42_noplan/results/frozen_controller.json',
        ROOT/'evidence/conference/20261206_g42_noplan/results/identity.json']
    write_json(DEST/'ANALYSIS_INPUTS.json',{p.relative_to(ROOT).as_posix():sha256(p) for p in provenance})
    seed_rows,states,raw=read_existing()
    table(DEST/'all_seed_scenario_comparisons.csv',seed_rows);table(DEST/'scenario_comparisons.csv',states)
    seed_summary=[]
    for seed in SEEDS:
        rs=[r for r in seed_rows if r['seed']==seed and r['split']=='test']
        seed_summary.append({'seed':seed,'full_mean_km':float(np.mean([r['full_300s_km'] for r in rs])),
            'fixed_RL_mean_km':float(np.mean([r['fixed_RL_300s_km'] for r in rs])),
            'morphing_gain_mean_km':float(np.mean([r['morphing_gain_km'] for r in rs])),
            'morphing_gain_min_km':float(min(r['morphing_gain_km'] for r in rs)),
            'RL_matched_gain_mean_m':float(np.mean([r['RL_gain_matched_km'] for r in rs])*1000),
            'RL_matched_positive':sum(r['RL_gain_matched_km']>1e-9 for r in rs),
            'RL_matched_negative':sum(r['RL_gain_matched_km']<-1e-9 for r in rs),
            'RL_matched_ties':sum(abs(r['RL_gain_matched_km'])<=1e-9 for r in rs)})
    table(DEST/'seed_summary.csv',seed_summary)
    ablation=load_ablation(raw) if (OUT/'COMPLETE.json').exists() else []
    if ablation:table(DEST/'nominal_execution_ablation.csv',ablation)
    test=[r for r in states if r['split']=='test'];nom=states[0]
    summary={'ablation_status':'COMPLETE' if ablation else 'RUNNING',
        'nominal':nom,'generalization':{'full_success_per_seed':[40]*7,'feedback_success':sum(r['feedback_completed'] for r in test),
            'feedback_failures':dict(Counter(r['feedback_outcome'] for r in test if not r['feedback_completed'])),
            'paired_common_complete':paired_summary([r['full_minus_feedback_km'] for r in test if r['feedback_completed']])},
        'morphing':paired_summary([r['morphing_gain_mean_km'] for r in test]),
        'RL_matched':paired_summary([r['RL_gain_mean_km'] for r in test]),
        'nonlearning_morphing':paired_summary([r['nonlearning_morph_gain_km'] for r in test]),
        'full_all40_mean_km':float(np.mean([r['full_mean_km'] for r in test])),
        'fixed_RL_all40_mean_km':float(np.mean([r['fixed_RL_mean_km'] for r in test])),
        'nominal_ablation':ablation,'seed_summary':seed_summary,
        'scope':'Study1: nominal only, frozen-policy execution dependency. Study2: whole-system retrospective generalization. Study3: paired independently trained fixed/morph seeds.'}
    if ablation:
        eligible=[r for r in ablation if r['full_minus_ablated_km'] is not None]
        summary['ablation_aggregate']={
            'full_completed':sum(r['full_completed'] for r in ablation),
            'ablated_completed':sum(r['ablated_completed'] for r in ablation),
            'full_mean_km':float(np.mean([r['full_300s_km'] for r in eligible])),
            'ablated_mean_km':float(np.mean([r['ablated_300s_km'] for r in eligible])),
            'mean_gain_km':float(np.mean([r['full_minus_ablated_km'] for r in eligible])),
            'positive_pairs':sum(r['full_minus_ablated_km']>0 for r in eligible),
            'physical_violations':sum(r['full_physical_violations']+r['ablated_physical_violations'] for r in ablation),
            'executed_emergency_OCP_steps':sum(r['full_emergency_OCP_executed']+r['ablated_emergency_OCP_executed'] for r in ablation),
            'total_two_stage_wall_s':load(OUT/'SMOKE.json')['wall_s']+load(OUT/'COMPLETE.json')['wall_s']}
    write_json(DEST/'SUMMARY.json',summary);plots(ablation,states,seed_rows)
    if ablation:trajectory_plot()
    lines=['# 300 s最大航程：三项仿真实验','',
        '采用G42母构型和2089个可选构型，排除F8D_01351与F8D_00081。全部7个独立RL种子均保留；每个策略内部的5网络集成不当作5次独立训练。原始源码、物理配置与冻结权重未修改。','',
        '## 1. 常规双阶段轨迹优化执行层消融','',
        '按用户选择，冻结既有RL策略，只将physical.primary_controller由surrogate替换为physics_baseline。后者采用当前马赫数与当前等升力攻角反求；完整组和消融组在同一本机、同一名义初态成对执行。共14条新飞行，不重新训练RL。','',
        '保持选形、8 s过渡、3 s执行、12 s决策、后置安全校正、30 s前视、独立审计、认证器动作筛选和真实OCP应急接管。前视内部仍可调用原代理。因此这是常规规划消融，不是整个系统完全没有优化；它检验冻结策略对常规规划模块的依赖，不等同于无规划方法重新训练后的上限。','']
    if ablation:
        lines+=['| 种子 | 完整/km | 消融/km | 差值/km | 完整/消融真实OCP执行段 |','|---:|---:|---:|---:|---:|']
        for r in ablation:
            fmt=lambda x:'未完成' if x is None else '%.6f'%x
            lines+=['| %d | %s | %s | %s | %d / %d |'%(r['seed'],fmt(r['full_300s_km']),fmt(r['ablated_300s_km']),fmt(r['full_minus_ablated_km']),r['full_emergency_OCP_executed'],r['ablated_emergency_OCP_executed'])]
        delta=[r['full_minus_ablated_km'] for r in ablation if r['full_minus_ablated_km'] is not None]
        lines+=['','完成数：完整%d/7，消融%d/7；共同完成策略的平均差值%s km。'%(sum(r['full_completed'] for r in ablation),sum(r['ablated_completed'] for r in ablation),'%.6f'%np.mean(delta) if delta else '无可比完整飞行'),
            '本机完整组与原云端名义结果的最大绝对航程差为%.9f m；运行环境及墙钟超时诊断单独保留。'%max(abs(r['local_full_minus_original_m']) for r in ablation),
            '各次执行的安全校正、前视、应急OCP、动作替换、认证拒绝统计见execution_diagnostics.json；原始步骤与证书全部归档。','']
        full_seconds=[r['full_wall_s'] for r in ablation];ab_seconds=[r['ablated_wall_s'] for r in ablation]
        elapsed=load(OUT/'COMPLETE.json')['wall_s']+load(OUT/'SMOKE.json')['wall_s']
        lines+=['两阶段实际运行墙钟合计%.2f s（首对核验运行＋余下批次，2个worker；批次复用首对，不重复飞行）。完整组单飞行中位耗时%.2f s，消融组%.2f s；首对包含首次编译开销。'%(elapsed,float(np.median(full_seconds)),float(np.median(ab_seconds))),
            '原始日志中的FAST_APPROXIMATE、NETWORK_PLAN_ALREADY_SAFE等字段是历史通用命名；实际主控制器依据identity.json的primary_controller核对，不能用这些字符串判断是否调用代理。','']
        with (DEST/'seed17_trajectory.csv').open(encoding='utf-8-sig') as f: trace=list(csv.DictReader(f))
        ft=[r for r in trace if r['method']=='full'];at=[r for r in trace if r['method']=='ablated']
        lines+=['预先指定的种子17示例中，完整组较早调整升力；实际CL峰值为%.5f，消融组为%.5f。完整组末速高%.3f m/s。该轨迹说明两种执行层形成了不同的能量耗散过程；它不是额外的独立实验，也不能把执行层差异改称RL收益。'%(max(float(r['CL']) for r in ft),max(float(r['CL']) for r in at),float(ft[-1]['V_mps'])-float(at[-1]['V_mps'])),'']
    else: lines+=['本项正在运行，尚无最终消融结论。','']
    g=summary['generalization']['paired_common_complete'];m=summary['morphing'];rl=summary['RL_matched']
    lines+=['## 2. 跨初态泛化：完整方法与固定G42＋航迹角反馈','',
        '40个初态覆盖高度±2000 m、速度±100 m/s；完整方法每个种子均40/40完成，基础反馈29/40完成，11例因动压约束终止。基础反馈无离线规划、无OCP代理、无RL、无主动安全保护，只有同物理模型的事后约束判定。','',
        '双方共同完成的%d个初态，完整方法平均多飞%.6f km，按初态配对重采样95%%描述区间[%.6f, %.6f] km。名义初态完整方法%.6f km，基础反馈%.6f km。'%(g['n_scenarios'],g['mean_km'],*g['CI95_km'],nom['full_mean_km'],nom['feedback_300s_km']),'',
        '这体现整套方法在跨初态下的表现，差异包含规划、变构、RL和主动保护，不能全部归为RL。基础反馈参数在9个开发初态整定，选择航迹角−1°、时间常数60 s；60 s位于预设搜索上界。没有按期望航程削弱基线。40个评价初态已在此前实验中公开，本轮属于追溯补充比较，不是新独立确认集。','',
        '为直接检查RL本身，同允许变构、同执行层的RL与常值CL=0.025比较：平均增益%.3f m，95%%描述区间[%.3f, %.3f] m；正/负/持平初态数%d/%d/%d。两者均40/40完成，因此本数据没有证明RL提高完成率。'%(rl['mean_km']*1000,rl['CI95_km'][0]*1000,rl['CI95_km'][1]*1000,rl['positive'],rl['negative'],rl['ties']),'',
        '## 3. 允许变构与固定G42的配对比较','',
        '比较相同7个种子、相同训练预算、相同执行层及初态的分别训练策略。固定组日志验证构型不变、切换次数为0；不是把常值CL误当固定构型。','',
        '全部40个初态按种子配对后取均值，允许变构比固定G42平均多飞%.6f km，95%%描述区间[%.6f, %.6f] km；正/负/持平初态%d/%d/%d。两组每个种子均40/40完成。'%(m['mean_km'],*m['CI95_km'],m['positive'],m['negative'],m['ties']),
        '平均航程：完整变构RL %.6f km，固定G42 RL %.6f km。非学习条件下变构平均增益%.6f km。'%(summary['full_all40_mean_km'],summary['fixed_RL_all40_mean_km'],summary['nonlearning_morphing']['mean_km']),'',
        '## 各独立训练种子','',
        '| 种子 | 变构RL均值/km | 固定RL均值/km | 变构增益/km | 同执行层RL增益/m | RL正/负/持平初态 |',
        '|---:|---:|---:|---:|---:|---:|']
    for r in seed_summary:
        lines+=['| %d | %.6f | %.6f | %.6f | %.3f | %d/%d/%d |'%(r['seed'],r['full_mean_km'],r['fixed_RL_mean_km'],r['morphing_gain_mean_km'],r['RL_matched_gain_mean_m'],r['RL_matched_positive'],r['RL_matched_negative'],r['RL_matched_ties'])]
    lines+=['','## 图表与统计口径','',
        '- 01：名义初态的7种子成对执行层消融。',
        '- 02：全部40初态的完整方法／基础反馈航程与完成状态。',
        '- 03：有／无变构的逐初态配对航程差。',
        '- 04：同执行层条件下RL自身的逐初态增量。',
        '- 05：预先指定首个种子17的实际飞行轨迹，非事后挑选最有利案例。',
        '- PNG、PDF和逐案例CSV同时交付；图内不放标题。',
        '- 三组差值来自不同对照条件与评价范围，不可相加作为整套方法的总增益。',
        '- 误差线为7种子最小—最大范围，不是置信区间。95%区间按40个初态重采样，未将280个相关种子—初态组合当作280个独立初态。',
        '- 终止距离单独列出，未完成飞行的300 s航程为空；不以填零或截断距离制造差值。','']
    if (OUT/'VERIFIED.json').exists():
        check=load(OUT/'VERIFIED.json')
        diagnostics=load(DEST/'execution_diagnostics.json')
        certificate_refusals=sum(sum(v['certificate_failure_reasons'].values()) for k,v in diagnostics.items() if k.startswith('ablated_'))
        totals=summary['ablation_aggregate']
        archive=load(EVIDENCE/'RAW_MANIFEST.json') if (EVIDENCE/'RAW_MANIFEST.json').exists() else None
        lines+=['## 交付核验','',
            '11项数据与实验定义测试通过；%d条新飞行共%d个3 s执行段全部复算，RK4状态最大误差%.1g；冻结RL动作逐步重放一致，8 s过渡锁定及%d项原始资产哈希通过。'%(check['new_flights'],check['executed_3s_blocks_reintegrated'],check['max_RK4_state_error'],check['original_asset_hashes_checked']),
            '完整组完成%d/7，消融组完成%d/7；记录的真实物理越限为%d，应急OCP实际执行段为%d。消融组%d次候选认证未获通过；候选认证拒绝数与最终失败飞行数分别统计。'%(totals['full_completed'],totals['ablated_completed'],totals['physical_violations'],totals['executed_emergency_OCP_steps'],certificate_refusals),'',
            '完整原始新飞行证据见../raw_flights.zip；逐文件SHA256与ZIP哈希见../RAW_MANIFEST.json。执行提交为%s，结果在独立分支conference-300s-module-study-20261206。原始run目录及历史证据全部保留。'%load(OUT/'RUN_IDENTITY.json')['source_commit'],'']
        if archive:lines+=['归档包含%d个文件，ZIP SHA256为`%s`。'%(len(archive['files']),archive['archive_sha256']),'']
    (DEST/'REPORT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['nominal_ablation','nominal']},ensure_ascii=False))

if __name__=='__main__':main()
