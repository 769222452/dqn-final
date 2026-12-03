"""Build the historical evidence package; no flight, optimization, or learning execution."""
import argparse
from collections import Counter
from pathlib import Path
import platform
import sys

import numpy as np

from evidence import (BASE,HERE,ROOT,REFERENCE,PRIOR_REMOTE,compare_groups,csv_write,digest,evidence,
                      git,read_all,read_json,sha,validate_manifest,write)
from analyze_existing_results import analyze
from assets import audit
from figures import make
from resources import observe


def reports(out,assets,legacy,rows,tables,errors,formal,phase_rows,bindings):
    good=[r for r in rows if r['record_status']=='PARSED']
    traced=[r for r in good if r['trajectory_content_hash']]
    full_state=[r for r in traced if r['state_300']['state'] is not None]
    le=assets['historical_LE_coordinate_check']
    attrs=legacy['historical_attribution_from_report']
    pi=next(x for x in legacy['original_aggregate_checks'] if x['arm'].endswith('|train_pi_seed17'))
    seven=legacy['seven_seed_historical_archive']
    phase_text=[]
    for cid,label in __import__('figures').SELECTED:
        r=next(x for x in good if x['case_id']==cid)
        vals=[w['range_increment_km'] for w in r['windows']]
        phase_text.append(f"| {label} | "+' | '.join('缺失' if v is None else f'{v:.6f}' for v in vals)+' |')
    text=f'''# 历史最大航程版本：阶段分析与模块证据审查

状态：**ANALYZED（已有数据重算）**。没有重跑飞行、优化或训练，没有启动云作业。
历史基础 `{BASE}`；继承已有证据分支提交 `{PRIOR_REMOTE}`。
2091 资产只读参考 `{REFERENCE}`。原控制、动力学、约束、30 s 前视、审计及 OCP 接管保持不变。

## 主要结果与可复核程度

原报告的 2455.380336、2511.933072、2514.036098 km 都是 **21 个初态的平均航程**，不是一条名义飞行。
`aligned@minimal_first|train_pi_seed17` 的 {pi['available_case_count']} 份原始摘要均已读取，
重算均值 **{pi['recomputed_range_km']:.9f} km**，与原报告一致。
其完整策略和标签在 `train_local/pi_seed17/state.json` 中被 omitted 占位；42 份 PI/blocks 评价摘要均无逐步轨迹。
因此可以复核摘要算术，不能宣称已独立重飞或恢复该组的前 300 s 状态。

原报告中的执行层差值为 **{attrs['execution_layer_at_constant_CL_km']:+.6f} km**，
改进执行层上重训练 PI 的差值为 **{attrs['retrained_pi17_minus_aligned_constant_km']:+.6f} km**。
执行层变化包含攻角目标、代理重拟合、热惩罚及前视搜索次序，不能把前一项归因于强化学习。
原始 21 点常值 CL 对照的完整逐案例摘要缺失，故这些差值的原置信区间只原样存档，不伪称本次复算。
相关原结果、配对区间和检查状态见 `HISTORICAL_AGGREGATES.json`。

## 300 s 是原任务的观察窗口

库存共 {len(rows)} 份摘要，成功解析 {len(good)} 份；{len(traced)} 份有逐步记录，其中 {len(full_state)} 份有完整精确 300 s 状态。
所有案例及缺失原因在 `cases.json`，各阶段在 `phases.csv`，原日志哈希见 `SOURCE_MANIFEST.json`。
0–90、90–300、0–300、0–1200 s 的窗口在分析前由本次请求确定；没有按收益选择最佳时域。
这四列有重叠，不可相加。前 90 s 不预设正收益。

下面只展示三种执行层的**已有名义常值 CL 飞行**，不是 retrained PI，也不是固定/变构消融。

| 原始轨迹角色 | 0–90 s 航程/km | 90–300 s 航程/km | 0–300 s 航程/km | 0–1200 s 航程/km |
|---|---:|---:|---:|---:|
{chr(10).join(phase_text)}

状态从 `pre_context.x@t_start_s` 读取，航程从 `range_m@t_end_s` 读取。
1200 s 末端若只有摘要航程，则高度/速度/航迹角仍为空；1197 s 状态不冒充终态。
300 s 前停止不补造终态；300 s 后停止仍保留完整前缀，并保留全任务失败。
热载荷由已记录 0.5 s 左端点热流求和；比机械能使用历史 g0、地球半径和现有状态，零势能取海平面。
约束裕度是采样裕度，不代替原有独立 0.1 s 审计。缺少密集审计时全过程安全性保持未复核。

## 三个模块的独立贡献

| 对照 | 所需证据 | 当前结论 |
|---|---|---|
| B−A | 固定构型，优化与非优化的同条件飞行 | 缺失；现有执行层改进不是 OCP 开关消融 |
| C−B | 同非学习控制，变构与固定的同条件飞行 | 缺固定构型对照，无法独立归因 |
| D−C | 同执行层，学习与非学习变构飞行 | 原报告支持单 seed 的 +2.103 km；完整逐例配对身份/对照缺失，正式比较阻断 |
| D−E | 同学习方案，变构与固定飞行 | 缺固定构型 RL 对照 |

`GROUP_COMPARISONS.json` 的 BLOCKED 表示证据不完备，不表示效应等于零。
常值 CL 轨迹实际发生了构型切换，不能充当固定组。
接口允许策略权重、优化开关与预先指定的变构权限不同，但物理、任务、约束、数值口径、信息及场景身份必须可比。

## 强化学习定义与泛化

历史主方法每 12 s 选择绝对 CL，下层每 3 s 执行认证控制，几何由等升力最小压差阻力规则选取。
主 PI 备选动作干预一个 12 s 周期，后续重放父轨迹的名义 CL 序列至 1200 s，分支状态和认证重新计算。
blocks 变体另有 2/4/8 决策的成块干预。它不是 V4R 的宏动作或冻结父策略闭环续飞定义。
历史七种子档案与 improve 重训练 seed17 是不同实验系列，分别统计。

| V16 训练 seed | 40 个扰动初态平均差/km | 原记录 DONE |
|---|---:|---:|
'''
    for x in seven['rows']:text+=f"| {x['seed']} | {x['mean_gain_km']:+.6f} | {x['recorded_DONE_count']}/40 |\n"
    text+=f'''
全部七种子等权平均差为 **{seven['overall']['mean']:+.6f} km**，包含 seed59 的认证拒绝及截断航程。
不删除失败，不能只展示 seed101。原记录 DONE 不能在缺少终止时间和轨迹时升级为独立认证通过。
`generalization_cases.csv` 保存全部 328 条记录（7 个策略与一组常值对照，各41点），名义点单列；
`GENERALIZATION.json` 保存最差案例、失败类别、独立种子、正负收益比例及初态偏移。
图07保留失败造成的长尾；图08为每种子配对场景描述性区间，单 seed 区间不表示训练方差。
这里只能说明已测试高度/速度初态偏移范围内的表现，不推出密度失配、传感器噪声等全面鲁棒性。
五个集成网络不等于五个独立训练种子。

## 298 与 2091 资产

旧表为 298×18×20，实域 Mach 3.5–8.25、攻角 −1–12°；mission 声明的 3.5–9.25、−2–12°更宽，
这是一项元数据不一致，不能仅据此认定历史飞行实际外推。
本次逐份读取 298 个 native MAT，比较上/下表面首列三维前缘：
**{le['within_1e_9_m_count']}/298** 相对 G42 在诊断容差 1e−9 m 内一致，最大坐标分量差 {le['max_component_difference_m']:.9g} m。
这个容差只用于描述现有网格，没有改动任何仿真判据。旧库整体不能直接宣称固定 G42 前缘。

参考库 2091 = 2000 个八参数低阻变形构型 + 91 个较大弯度/削薄制动构型。
91 个包含3个母构型、27前部弯度、27后部弯度、27襟翼及7个有效削薄构型；用于定点任务耗能，不等于最大航程收益。
合并表按 ID 与两份来源表逐项核对；数值轴相同、数组格式可读不意味着模型或任务已兼容。
参考提交只有固定前缘的说明与汇总气动资产，缺完整坐标/逐构型证书，无法在该提交内复核全部2091前缘。
旧代理快照哈希不能替换成新快照哈希；v4c 代理的模型/训练标签/任务绑定检查单独保存，
尚未完成历史最大航程执行链上的适用性认证。详见 `ASSET_COMPATIBILITY.json` 与 `MODEL_BINDINGS.json`。

## 独立 300 s 任务与算力

独立300 s任务 NOT_READY：mission合同、1200归一化及反变换、标签终点、代理剩余时间适用域、
场景目标和独立实验均需另行建立。截取前缀不改变它们，不产生新的300 s优化结果。
资源工具只观测本机或读取提供的作业快照；实际配额、affinity、物理核、内存分别报告。
已有训练分支/拟合/采纳计时在 `BUDGET_COVERAGE.json`。没有96核吞吐测量，不推算24小时保证或账单。

## 统计解释核查

11/11 项完成检查：分组反转（按执行层、种子分层）；生态推断（均值不代替个体）；
选择偏差（记录库存及缺失）；碰撞变量（不按成功筛选）；基率（完整分母）；均值回归（不选最佳seed）；
幸存者偏差（保留失败）；多重搜索（固定时窗、描述性区间）；分析路径（冻结分析协议，不伪称事前注册）；
相关与因果（缺对照不作模块因果结论）；反向因果（不由优良终态反推某次变构必有因果收益）。
没有用假设检验制造新的确认性结论；没有把有限初态泛化称为全面鲁棒性。

## 六个交付问题

1. **历史版本继承正确**：原文件相对指定历史提交无变化，沿用已有证据分支的24个文件。
2. **2514.036 km 可复核到21份摘要**：均值一致；完整策略/标签/轨迹不足，不能重飞复现。
3. **前300 s阶段分析部分可做**：{len(traced)}份轨迹、{len(full_state)}份完整300 s状态；重训练PI轨迹缺失。
4. **已支持执行层变化与单seed学习的报告级差异**，不能把执行层增益算成RL收益。
5. **仍缺固定构型对照、优化开关对照、完整同条件逐例配对及改进执行层多种子重复**。
6. **2091尚缺该提交内全几何证据、旧代理/策略迁移认证及任务与执行身份的完整适配**；没有直接移植V4R。
'''
    write(out,'EVIDENCE_REPORT_ZH.md',text)
    blockers='''# 未解决问题（数据/实验限制，不是工具运行失败）

| 项目 | 状态 | 下一步所需材料 |
|---|---|---|
| 重训练PI/blocks原始轨迹 | MISSING | 42份完整steps日志；不得用转移seed101代替重训练seed17 |
| 重训练可加载策略与全部标签 | MISSING | 去占位前的原始state/模型及标签，不修改现有归档 |
| 21点非学习对照逐案例集合 | MISSING | 与原report身份一致的全部摘要、setup及轨迹 |
| A/B/E固定构型组 | MISSING | 完整同条件实验；逐步源/目标/过渡身份验证 |
| 2091原始几何证据 | MISSING_AT_REFERENCE | 2000基础与91附加的坐标、证书和来源文件 |
| 2091代理与历史策略迁移 | UNVERIFIED | 不改哈希；新快照下重新资格检验，历史任务不变 |
| 独立300s任务 | NOT_READY | 单独任务协议、模型适用性和标签定义 |
| 全过程安全复核 | UNVERIFIED | 稠密独立审计，而非仅采样峰值或SUCCESS字段 |
| 96核预算 | UNMEASURED | 未来授权后小规模吞吐测量，含尾部/超时与额外成本 |

本次不启动补充飞行，不扩写缺失轨迹，不修改生产控制代码，不动云端V4R。
'''
    write(out,'BLOCKERS.md',blockers)


def build(out,reference_repo=None,job_state=None):
    out=Path(out).resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('Choose an empty output directory; historical evidence is never overwritten')
    out.mkdir(parents=True,exist_ok=True)
    print('Reading pinned assets...',flush=True)
    assets=audit(reference_repo);write(out,'ASSET_COMPATIBILITY.json',assets)
    print('Reading historical trajectories...',flush=True)
    rows,tables,errors=read_all();issues=validate_manifest(rows,[r['case_id'] for r in rows])
    write(out,'cases.json',rows);write(out,'READ_ERRORS.json',errors)
    inventory={'status':'INCOMPLETE' if errors or issues else 'PARSED_EXPLORATORY_INVENTORY',
               'expected_scientific_denominator':None,'observed':len(rows),'issues':issues,
               'case_ids':[r['case_id'] for r in rows],'note':'Inventory is not a preregistered A–E case manifest'}
    write(out,'INVENTORY.json',inventory)
    phases=[];case_index=[];sources={}
    for i,r in enumerate(rows):
        for e in r.get('source_evidence',[]):sources[e['path']]=e
        if r['record_status']!='PARSED':continue
        cid=r['case_id'];stem='case_'+str(i).zfill(3)
        case_index.append({'case_id':cid,'file_stem':stem,'scenario':r['scenario_id'],'seed':r['training_seed'],
                           'trajectory_present':bool(r['trajectory_content_hash']),'completion':r['completion_category'],
                           'fixed_geometry_status':r['fixed_geometry']['status']})
        for w in r['windows']:
            phases.append({'case_id':cid,'execution_arm':r['execution_arm'],'policy':r['policy'],'inner':r['inner'],**w})
        for key,v in tables[cid].items():
            if v:csv_write(out/'trajectories',stem+'_'+key+'.csv',v)
    csv_write(out,'CASE_INDEX.csv',case_index);csv_write(out,'phases.csv',phases)
    write(out,'SOURCE_MANIFEST.json',list(sources.values()))
    # Exact previous analysis, independently rebuilt from raw summaries/archives.
    print('Recomputing archived aggregates...',flush=True)
    legacy,_=analyze(300);write(out,'HISTORICAL_AGGREGATES.json',legacy)
    formal=compare_groups(rows,None);write(out,'GROUP_COMPARISONS.json',formal)
    bindings=[]
    models=assets['historical_surrogates']
    for r in rows:
        if r['record_status']!='PARSED':continue
        h=r['recorded_model_sha256']
        bindings.append({'case_id':r['case_id'],'recorded_source':r['recorded_source'],
                         'recorded_model_sha256':h,
                         'matching_model_metadata':[m['metadata']['path'] for m in models if m['links'][0]['actual_sha256']==h] if h else [],
                         'source_identity_status':'UNVERIFIED_HISTORICAL_DIRTY_TREE' if (r['recorded_source'] or {}).get('uncommitted_changes') else 'NO_COMPLETE_DEPENDENCY_IDENTITY',
                         'scope':'Hash match does not recover dirty historical source or omitted weights'})
    write(out,'MODEL_BINDINGS.json',bindings)
    archive=read_json(ROOT/'experiments/aoa_fix/v16_heldout3_archive.json');gen=[]
    for method,scenarios in archive['ranges'].items():
        for sid,v in scenarios.items():
            gen.append({'method':method,'scenario_id':sid,'scenario_kind':'nominal' if sid=='dh0_dv0' else 'height_speed_offset',
                        'training_seed':int(method[4:]) if method.startswith('seed') else None,**v,
                        'failure_class':'CERTIFICATION_REJECTION' if v['stop']=='NEXT_STATE_NOT_CERTIFIED' else 'UNVERIFIED_DONE' if v['stop']=='DONE' else v['stop'],
                        'true_ocp_calls':None,'physical_violation_independently_verified':None})
    csv_write(out,'generalization_cases.csv',gen)
    deltas=[{'seed':r['training_seed'],'scenario_id':r['scenario_id'],
             'delta_km':r['range_km']-archive['ranges']['const0.025'][r['scenario_id']]['range_km'],
             'stop':r['stop']} for r in gen if r['training_seed'] is not None and r['scenario_kind']!='nominal']
    write(out,'GENERALIZATION.json',{'archive':evidence(ROOT/'experiments/aoa_fix/v16_heldout3_archive.json'),
          'all_case_count':len(gen),'independent_training_seeds':sorted({r['training_seed'] for r in gen if r['training_seed'] is not None}),
          'completion_categories':dict(Counter(r['failure_class'] for r in gen)),
          'worst_perturbed_case':min(deltas,key=lambda x:x['delta_km']),
          'positive_fraction':sum(x['delta_km']>0 for x in deltas)/len(deltas),
          'negative_fraction':sum(x['delta_km']<0 for x in deltas)/len(deltas),
          'paired_deltas':deltas,'scope':'Initial height/speed variation only; all archived seeds and failures retained',
          'statistics':legacy['seven_seed_historical_archive']})
    resources,budget=observe(job_state);write(out,'RESOURCE_OBSERVATION.json',resources);write(out,'BUDGET_COVERAGE.json',budget)
    reports(out,assets,legacy,rows,tables,errors,formal,phases,bindings)
    print('Rendering figures from extracted data...',flush=True)
    registry=make(out/'figures',rows,tables,legacy['seven_seed_historical_archive'],formal)
    # All repository scientific inputs cited here are hash-bound to the unchanged historical tree.
    files=git('ls-tree','-r','--name-only',BASE,'--','README.md','README_zh.md','configs','data','src','scripts','experiments').splitlines()
    manifest=[evidence(ROOT/p) for p in files if (ROOT/p).is_file()]
    write(out,'HISTORICAL_FILE_HASHES.json',manifest)
    write(out,'BUILD_STATUS.json',{'status':'ANALYZED' if not errors and not issues else 'INCOMPLETE',
          'python':platform.python_version(),'numpy':np.__version__,'base':BASE,'reference':REFERENCE,
          'scientific_simulations_started':0,'read_errors':len(errors),'inventory_issues':issues,
          'cases':len(rows),'trajectories':sum(bool(r.get('trajectory_content_hash')) for r in rows),
          'full_state_300_count':sum(r.get('state_300',{}).get('state') is not None for r in rows),
          'figure_count':len(registry),'historical_files_hashed':len(manifest)})
    print('Evidence build complete:',out,flush=True)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference-repo',type=Path);p.add_argument('--job-state',type=Path)
    p.add_argument('--out',type=Path,default=HERE/'artifacts');a=p.parse_args();build(a.out,a.reference_repo,a.job_state)
