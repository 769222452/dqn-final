"""Read frozen results and write only the operations delivery summary."""
from pathlib import Path
import csv, json, hashlib, collections
from datetime import datetime, timezone, timedelta

REPO=Path('E:/work/target-rl-plan-20261201')
OPS=Path('E:/work/plan_operations_20261201')
ROOT=REPO/'runs/v4p_plan_20261201/F8D2000B/plan'
REPORT=ROOT/'report'
OUT=OPS/'delivery'
OUT.mkdir(exist_ok=True)
J=lambda p:json.loads(p.read_text(encoding='utf-8'))
identity=J(ROOT/'identity.json')
stage=[json.loads(s) for s in (ROOT/'stage_history.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
assert stage[-1]['stage']=='report' and stage[-1]['status']=='COMPLETE'
formal=stage[1:]
assert [s['stage'] for s in formal]==['prepare','prefix','labels','learn','deploy','report']
local=timezone(timedelta(hours=8))
fmt=lambda s:datetime.fromisoformat(s).astimezone(local).strftime('%Y-%m-%d %H:%M:%S')
elapsed=(datetime.fromisoformat(formal[-1]['ended'])-datetime.fromisoformat(formal[0]['started'])).total_seconds()
rows=list(csv.DictReader((REPORT/'closed_loop_methods.csv').open(encoding='utf-8')))
unique=[r for r in rows if r['actual_unique']=='True']
assert len(rows)==41 and len(unique)==25
assert all(int(r['n'])==32 and r['status']=='COMPLETE' for r in rows)
groups=collections.defaultdict(list)
for r in rows:groups[(r['kind'],r['target'])].append(r)
diag=J(REPORT/'label_diagnostics/summary.json')
counts=J(REPORT/'actual_execution_counts.json')
audit=J(REPORT/'learning_artifact_audit.json')
assert diag['labels']==2048 and diag['states']==128 and audit['status']=='PASS'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
duration=lambda n:f'{int(n)//3600:02d}:{int(n)%3600//60:02d}:{n%60:05.2f}'
L=[
'# 计划级学习可行性实验运行总结', '',
'正式计算与报告已完成。现有16种计划中存在可测的改进空间，神经网络选择器相对起点规则取得正的平均回报差，但独立闭环结果尚不能证明其稳定优于岭回归。因此本次止于可行性实验，不追加多轮策略迭代。', '',
'## 1. 运行身份与时间', '',
f'- 上游：`certified-v4 @ e33883cdd6b01d1a68e853ad0cb43ba16bfe1be5`。',
f'- 冻结正式源码：`{identity["source"]["commit"]}`。正式采样以后未修改冻结源码或科学配置。',
f'- 实验身份：`{identity["id"]}`。',
'- 独立版本：`V4P/1`；输出：`runs/v4p_plan_20261201/F8D2000B/plan`。原 v4c/v4d/v4e 历史结果未覆盖或删除。',
f'- 正式开始：**{fmt(formal[0]["started"])}（北京时间）**。',
f'- 正式报告结束：**{fmt(formal[-1]["ended"])}（北京时间）**。',
f'- 正式流水线总墙钟：**11小时13分45.485秒（{elapsed:.6f} s）**。此时长不包括先前的环境准备、工程修复、测试，以及后续的只读轨迹提取和交付整理。',
'- `stage_history.jsonl` 另有正式启动前一次 14.685 s 的 prepare 记录；它未重复计入上述正式总时长。', '',
'| 阶段 | 北京时间开始 | 北京时间结束 | 阶段墙钟（时:分:秒） | 状态 |',
'|---|---|---|---:|---|',
]
for s in formal:L.append(f'| {s["stage"]} | {fmt(s["started"])} | {fmt(s["ended"])} | {duration(s["wall_s"])} | COMPLETE |')
L += ['', '标签分支累计 worker 墙钟为 33.435 h，实际唯一部署累计 worker 墙钟为 19.923 h。并行 worker 时间不可当作用户等待时间；报告阶段还包含原始证据校验及统计绘图。', '',
'## 2. 物理链、运行资源与工程核验', '',
'正式标签与闭环评价均使用原真实认证执行链，保留 F8D2000B 的2091个构型及96个候选、P2气动和纵向动力学、1200 s任务、8 s变构与指令锁定、12 s反馈及3 s执行、双阶段OCP代理、后置校正器、30 s前视、独立约束审计、L2扰动和模型失配。真实OCP备用接管保持开启。命中仍要求航程误差不超过5 km、末速误差不超过25 m/s，并满足原有约束。', '',
'运行入口为 `python -m target_rl.offline_plan formal --workers 5`，使用独立的 `configs/plan_feasibility_20261201.yaml`。内部名义预测保留原用途，没有替代生成标签和评价的实际飞行。', '',
'| 项目 | 已记录值 |', '|---|---|',
f'| 操作系统 | {identity["resources"]["platform"]} |',
'| CPU资源 | 6个物理核、12个逻辑核；5个worker |',
'| 内存 | 16 GiB |',
f'| Python | {identity["runtime"]["python"]}（CPython） |',
f'| NumPy / SciPy | {identity["runtime"]["packages"]["numpy"]} / {identity["runtime"]["packages"]["scipy"]} |',
f'| scikit-learn / CasADi | {identity["runtime"]["packages"]["scikit-learn"]} / {identity["runtime"]["packages"]["casadi"]} |',
f'| Numba / Matplotlib | {identity["runtime"]["packages"]["numba"]} / {identity["runtime"]["packages"]["matplotlib"]} |',
'| 数值库线程 | OMP、OpenBLAS、MKL、NumExpr 均为1 |', '',
'冻结身份记录了上述CPU核数，未记录CPU型号，不能从核数反推出型号。完整依赖清单见运维 `pip-freeze.txt` 和实验 `identity.json`。', '',
'- 相关单元测试：**63 passed in 45.51 s**，原始输出见 `final_preflight_tests.log`。',
'- 真实认证链12 s烟测：原执行、加证据记录的执行、完整状态恢复后执行逐位一致。',
'- 1200 s工程基准：67.910 s墙钟，正常飞完但未命中，无实际约束越限。它不是正式独立采纳结果。',
'- 128个BASE反事实续飞与各自独立前缀基准的回报、航程和末速差均为0，终止原因不一致数为0。',
f'- 已保存模型核验：{audit["checked_artifacts"]}个模型产物、{audit["outer_folds"]}个外折、{audit["reloaded_predictions"]}项重载选择全部复现；{audit["training_only_normalizers_checked"]}套归一化和{audit["disjoint_splits_checked"]}项拆分核查通过。',
'- 正式标准错误日志大小为0字节，流水线及报告均记录COMPLETE；科学失败单独保留，没有用程序成功退出掩盖失败分支。', '',
'## 3. 实际完成数量与失败分类', '',
'| 内容 | 实际完成 | 说明 |', '|---|---:|---|',
'| 基准前缀飞行 | 32/32 | 5命中、27正常未命中；均完成1200 s |',
'| 完整决策快照 | 128/128 | 32训练场景×4个高层时刻 |',
'| 计划反事实分支 | 2048/2048 | 每个状态16计划齐全，包含全部失败 |',
'| 冻结部署选择器版本 | 41 | 起点规则1个＋4类选择器×2目标×5种子 |',
'| 不同冻结推理策略 | 25 | 仅完全相同推理指纹共享飞行，别名保留 |',
'| 实际闭环飞行 | 800/800 | 25种不同推理策略×32独立采纳场景 |',
'| 方法—场景统计记录 | 1312 | 41×32，包含别名，不能称为1312条独立飞行 |', '',
'计划分支终点分类：', '',
'| 分类 | 数量 |', '|---|---:|',
]
for k in ['COMPLETED_HIT','COMPLETED_MISS','CERTIFICATION_REJECTED','AERODYNAMIC_MODEL_DOMAIN_EXIT']:
    label={'COMPLETED_HIT':'正常完成且命中','COMPLETED_MISS':'正常完成但未命中','CERTIFICATION_REJECTED':'认证拒绝','AERODYNAMIC_MODEL_DOMAIN_EXIT':'气动模型域退出'}[k]
    L.append(f'| {label} | {diag["overall_outcome_categories"][k]} |')
L += ['| 实际物理越限 | 0 |','| 执行拒绝或数值失败 | 0 |','',
'分支共有67项其他失败（59认证拒绝＋8气动模型域退出），不计作实际物理越限；正常未命中的1860项与这些失败分开统计。全部失败的标签、原因、飞行证据均保留。', '',
f'800条实际闭环飞行共有**{sum(int(r["hits"]) for r in unique)}命中、{sum(int(r["completed_misses"]) for r in unique)}正常未命中、0实际物理越限、0其他失败**，全部执行至1200 s。此合计覆盖不同方法在同一组32场景上的重复比较，不是800个独立扰动场景的总体命中率。', '',
'| 执行计数 | 前缀 | 标签分支新增 | 独立部署 |', '|---|---:|---:|---:|',
]
for k,label in [('committed_steps','实际执行步'),('attempted_certificates','认证尝试'),('oracle_attempts','真实OCP备用接管尝试'),('oracle_accepted','真实OCP接管方案获接受'),('oracle_pre_calls','真实OCP Pre调用'),('oracle_post_calls','真实OCP Post调用')]:
    L.append(f'| {label} | {counts["prefix"][k]} | {counts["branches"][k]} | {counts["deployment"][k]} |')
L += ['', '分支计数已扣除继承的前缀，别名未重复计费。部署阶段真实OCP调用为0，表示本批部署未触发该备用路径，不表示关闭了真实OCP。', '',
'## 4. 结果与三项科研判断', '',
'**计划空间有意义的提升空间：有。** 在t=0的32个训练场景中，起点规则命中5/32；在已枚举的16计划中逐场景事后选最优可达到15/32，平均回报提高0.526185；同一训练集上最优统一固定计划为9/32。t=300、600、900 s的事后最优命中分别为14、13、8。各时刻优势不能相加为完整策略的收益。', '',
'在已测子空间中，t=0只调整航程瞄准偏置就达到全部16计划相同的事后最优，单独调整制动条件没有增加命中。其他时刻的最优改进也主要由航程偏置提供。这个结果说明可改进性，不等于网络已经找到各场景最优计划。', '',
'**神经网络能利用一部分空间，但尚不能证明稳定超过经典选择器。** G为原命中回报，S为原平滑训练回报；S的正常结束值是 `-0.5 log2(1+(dD/5)^2+(dV/25)^2)`，失败仍按原规则给失败回报。两种目标分别拟合、分别部署，以下评价统一报告真实命中和原G，没有根据采纳结果选择目标。', '',
'下表按5个拟合种子取平均；起点规则只有一个版本。百分比的分母仍是每种子相同的32个场景，不把5种子当成新增独立场景。', '',
'| 方法 | 平均命中率 | 平均真实回报G | 平均绝对航程误差/km | 平均绝对末速误差/(m/s) |', '|---|---:|---:|---:|---:|',
]
names={('base',''):'起点规则',('fixed','G'):'固定计划/G',('fixed','S'):'固定计划/S',('schedule','G'):'分时计划/G',('schedule','S'):'分时计划/S',('ridge','G'):'岭回归/G',('ridge','S'):'岭回归/S',('mlp','G'):'五网络集成/G',('mlp','S'):'五网络集成/S'}
for key in names:
    rs=groups[key]; avg=lambda f:sum(float(r[f]) for r in rs)/len(rs)
    L.append(f'| {names[key]} | {avg("hit_rate")*100:.3f}% | {avg("mean_G"):.6f} | {avg("mean_abs_dD_km"):.3f} | {avg("mean_abs_dV_mps"):.3f} |')
L += ['',
'- 离线按场景留出：五网络集成G目标平均真实优势0.156160，95%场景区间[0.024458, 0.286593]；S目标为0.206774，[0.061927, 0.356025]。所有5种子的离线优势都为正，但同目标岭回归在每个种子上都更高。',
'- 完整闭环：五网络集成的G/S目标分别有5/5种子平均G高于起点，但对起点的平均增量区间分别为+0.1025 [-0.1345, +0.3439]和+0.1530 [-0.0673, +0.3825]，均跨0。',
'- 对较强经典参照岭回归/G：五网络集成/G的平均回报差为-0.0147 [-0.1079, +0.0768]，五网络集成/S为+0.0358 [-0.1175, +0.1825]，同样跨0。不能只拿单个最好种子或S目标的较高均值宣布胜出。',
'- 以上区间由每场景先平均5种子，再按32个场景做10000次bootstrap得到，未作多重比较校正。每种子及全部经典比较完整保留。', '',
'**是否进入正式计划级强化学习：本次证据尚不足，按冻结协议不进入多轮策略迭代。** 应先解释离线排名与闭环收益的差异、负收益计划选择及状态分布变化，保持经典对照和物理执行链。本轮标签的候选计划从分支时刻保持到终点，而部署会在后续高层时刻重新选计划，这个定义差异也需在正式策略迭代前处理；本次没有为得到更好结果改定义或追加训练。', '',
'32个采纳场景没有参与本次标签生成、拟合、归一化或阈值选择，但来自项目原有采纳集，不能称为项目历史上从未使用过的全新测试集。', '',
'## 5. 可追溯文件与交付位置', '',
f'正式根目录：`{ROOT.as_posix()}`。', '',
'| 交付内容 | 路径（相对正式根目录） |', '|---|---|',
'| 中文完整实验报告 | `report/PLAN_EXPERIMENT_REPORT_ZH.md` |',
'| 完整实验身份 | `identity.json` |',
'| 阶段起止与实时状态 | `stage_history.jsonl`、`stage_state.json`、`progress.json` |',
'| 全部原始计划标签 | `plan_labels.jsonl`、`store/states/` |',
'| 原始飞行、积分样本、证书、审计、OCP记录 | `evidence/` |',
'| 完整冻结选择器与归一化 | `learning/selectors/` |',
'| 外折模型与完整留出预测 | `learning/outer_cv/`、`report/offline_predictions.csv`、`report/offline_by_seed.csv` |',
'| 方法与场景闭环表 | `report/closed_loop_methods.csv`、`report/closed_loop_flights.csv` |',
'| 配对差值与置信区间 | `report/paired_method_comparisons.csv`、`report/paired_family_comparisons.json` |',
'| 计划空间与失败详细诊断 | `report/label_diagnostics/` |',
'| 模型重载和隔离审计 | `report/learning_artifact_audit.json` |',
'| 原始证据核查 | `report/raw_evidence_verification.csv` |',
'| 主要对比图 | `report/figures/01_plan_headroom.*` 至 `05_plan_selection.*` |',
'| 预先固定场景0的四方法轨迹后处理 | `report/representative/`（由独立运维脚本在正式结束后生成） |',
'| 正式报告时点哈希 | `report/SHA256SUMS` |', '',
f'工程修复和预注册协议位于 `{REPO.as_posix()}`，提交记录为 `c300ed7`（冻结工程实现）和`5f29824`（补入正式测试输出）。本总结不创建新的Git提交。', '',
f'运维脚本、测试及正式stdout/stderr保存在 `{OPS.as_posix()}`。派生轨迹工具为 `extract_trajectories.py`，仅解析现有证据，不增加飞行。最终交付应将本总结和派生文件加入单独的交付哈希，不覆盖正式报告原哈希清单。', '',
'所有原始证据保留在本地正式根目录，未删除、未上传GitHub。若制作便携摘要包，应明确其不含大型原始积分证据，并保留完整原始文件位置及哈希；不能称摘要包为全部原始数据。', '',
'## 6. 本总结的数据来源校验', '',
'| 文件 | SHA-256 |', '|---|---|',
]
for p in [ROOT/'identity.json',ROOT/'stage_history.jsonl',ROOT/'plan_labels.jsonl',REPORT/'PLAN_EXPERIMENT_REPORT_ZH.md',REPORT/'closed_loop_methods.csv',REPORT/'actual_execution_counts.json',REPORT/'learning_artifact_audit.json',OPS/'final_preflight_tests.log',OPS/'20261201_115505_formal.stdout.log',OPS/'20261201_115505_formal.stderr.log']:
    L.append(f'| `{p.as_posix()}` | `{sha(p)}` |')
L += ['', '本总结仅从已完成产物归纳计算。没有修改冻结源码、配置、预注册判据、已有正式报告或任何原始飞行数据。', '']
content='\n'.join(L)
dest=OUT/'RUN_SUMMARY_ZH.md'
if dest.exists() and dest.read_text(encoding='utf-8')!=content:raise RuntimeError('Different existing delivery summary; refusing overwrite')
dest.write_text(content,encoding='utf-8')
print(dest)
print('SHA256',sha(dest))
