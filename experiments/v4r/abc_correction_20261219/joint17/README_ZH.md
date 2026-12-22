# Center17 多时刻升力与阻力联合反事实学习

目标是验证原始 v15 修正网络能否通过一次有条件的短时干预改善。基准是种子 17 的允许变构方案。原有 1200 s 任务、L2、2091 构型、8 s 过渡和锁定、3 s 认证执行、代理、后置校正与独立审计不变。沿用中心区试验原有的真实备用 OCP 关闭和前视关闭配置。正式测试集不读取。成功要求完整飞行，航程误差绝对值不超过 5 km、末速误差绝对值不超过 25 m/s，并通过原约束判定。

## 动作

在 96、576、768、960、1104 s 评价原参考和以下候选。

* r− 或 r+ 对当期动压比参考临时加减 0.06，先限制在原参考范围和前一计划允许的修正幅度内。每 12 s 仍重新应用原动压限幅，再由原反馈产生升力目标和离散升力增量。r 增加通常使当前升力请求降低，不能把 r+ 称为升力增大。
* w− 或 w+ 把当前请求改到合法相邻档，保留 0 到 1 共六个档位。最低档仍允许更换低阻构型。
* joint− 或 joint+ 在相应 r 改动下同时向低阻侧移动一档，原本已是最低档则向上移动一档。仅研究这一组配合方向。
* 每次最多 48 s。768 s 只执行到 804 s 前，共 36 s。408 s 及 804 s 另设独立的 edge 候选，仅在新旧档位不同时向上一时刻的档位靠近一档，执行一个 12 s 周期。

每个时刻只比较单次干预和保持原策略。计划记忆按父网络更新，不用修改后的临时值覆盖。采集时对完整控制器、估计器、动力学、场景和过渡状态做进程内复制，重算所有后续飞行。原 v15 不能由初始条件直接推导到后缀，本程序要求先重放原前缀并核验。三个无干预重放含一个处于变构过渡中的状态。每个训练动作对都保留，未评价动作无标签。

## 学习与验证

采集前锁定候选，训练前锁定拟合规则。训练集 120 个完整场景，内部验证 40 个，开发集 120 个。旧 v15 和此前诊断已经使用过这些场景。结果仅支持内部方法比较。五个模型成员使用 17、23、31、41、53 初始化，不等于五次相互独立的端到端训练。

数据每行的主标签是原终局回报差。辅助输出为基准未命中、命中变化和两项终点差，提前失败不拟合缺失的终点差，但保留回报和成败标签。每个场景等权，内部依次按有候选的时刻和候选等权。每个训练折分别计算观测标准化和动作支持。五折场景留出分数用于选择已冻结网格内的决策阈值，不将调过阈值后的训练折外结果称为独立验证。岭回归和只回归优势的网络作训练内对照。

在线在每个检查点比较支持充分的候选。风险输出是回归分数，不代表校准后的概率。按优势均值减去成员总体标准差评分，严格超过阈值且达到风险门槛才允许出手。相同时按固定动作顺序。首次通过门槛可干预一次，此后恢复父策略。未通过时保留以后的决策机会。这样可以直接在训练父轨迹上比较第一次实际入选的标签，不累加多时刻收益。

训练折外必须有净新增命中、正平均回报差及无新增提前失败或真实越限。没有合格规则时只以固定保守阈值进行一次诊断。内部验证与开发各自须满足同样要求才采纳。默认加载器只使用通过上述审查的策略，否则执行 v15。显式 diagnostic=True 可复核候选。

## 复现

从本目录的上级启动。使用原 center17 已编译的 Python 环境。LABEL_SRC 指向冻结的 dqn-final 物理仓库 dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd，驱动目录以 2bf4da83d8a4803dceafa3d0f3004472361a3590 为基础。PYTHONPATH 包含上级、物理仓库的 src 和物理仓库。ADJ17_ROOT 指向已有 adjacent17_pilot_20261222 归档旁的原结果目录，JOINT17_ROOT 指向新建的独立空目录，二者同级。原始 center17、gen5、gen15 完整历史目录需要保留。

```text
python -B -m joint17.rollouts probe
python -B -m joint17.rollouts train
python -B -m joint17.tests
python -B -m joint17.learner seal
python -B -m joint17.audit_pairs
python -B -m joint17.timing_audit
python -B -m joint17.learner
python -B -m joint17.evaluate hold
python -B -m joint17.evaluate dev
python -B -m joint17.evaluate replay
python -B -m joint17.verification
```

可在首批候选完成后并行运行单元测试及 seal，完整拟合必须等待全部训练任务与审核结束。重启用相同命令，已完整且身份相同的任务可直接复用。中断时保留各分支记录，重新生成未完成场景的父轨迹并核对已有配对。不得把后缀跑分当作新的全任务闭环成绩。未改变物理代码和历史证据。

## 后续诊断的运行顺序

以下代码只产生独立的诊断证据。主方案和直接优势对照均使用同一个 candidate.json 携带的冻结权重，决策由各自的训练折外规则决定。直接优势对照去掉辅助损失、风险门槛并使用其自身选定的阈值，不宜归因为单一因素。

```text
python -B -m joint17.control_evaluation seal
python -B -m joint17.history
python -B -m joint17.diagnostics
python -B -m joint17.control_evaluation
python -B -m joint17.verify_trials
python -B -m joint17.duration seal
python -B -m joint17.consensus seal
python -B -m joint17.checks_extra
python -B -m joint17.duration probe
python -B -m joint17.duration run
python -B -m joint17.duration verify
python -B -m joint17.consensus run
python -B -m joint17.consensus verify
python -B -m joint17.panels
python -B -m joint17.charts
```

* history 在原始归档核验完整场景与控制器，提取训练集中教师、v1 至 v14 的历史终点，与本机重放 v15 逐任务对照。authority 的每个最优终点来自同一条实际分支，不能分别取航程和末速再拼接。
* duration 属于训练内探索，按任务编号顺序对 25 个未命中任务各选取一个未用过的成功任务。距离按航程和速度的目标区间宽度归一化，不匹配真实未来扰动。所有 50 个任务分别测试 r−、r+、w−、w+，从 96 s 开始连续 4 个 48 s 窗口。每个窗口根据更新后的状态重新计算相对修正，不可用则保持该周期原动作。首个周期必须匹配已验证的单周期对照。probe 的 8 个结果包含在 200 例内。该诊断不能估计总体命中率，不进入拟合。
* consensus 只保留 v15 的初始计划，后续各周期使用最近五代修正头（v11 至 v15）在相同观测、相同上次计划下各自归一化计算，再取六个有界输出的逐分量中位数。使用同一个训练种子的五代历史检查点。此对照不使用新增优势网络。
* 两个补充程序在实际试飞前各做了一次工程修正。duration 的附加计划时刻单独构造候选，避免误用主方案的时钟。consensus 的跨平台初始计划浮点比较容差为 1e−12，原离散指令和认证结果严格相等。保留未使用的早期设计摘要，以 duration_design_v2.json、consensus_design_v2.json 对应运行结果。取档、限幅、成功与安全判据没有变化。
* control_evaluation 与 duration 的原始干预和控制器信息保存在记录外层。主方案、直接优势对照、历代中位数均以 v15 为父网络。嵌套 flight.policy 标识父策略，不能当成整个增强策略的版本号。各运行还需核对驱动 SHA、权重和相应设计身份。
* 主方案入口 JointStudent(env) 会核对采纳记录。evaluate.fly(k, diagnostic=True) 和其他显式诊断入口只用于复核试验。原实验与正式策略均未覆盖。verify_trials 检查保存的可观测量、各候选和每次执行，不能仅凭观测记录重建估计器的全部内部状态。
* 最终归档采用 python -B -m joint17.package，要求将 tests、verification、checks_extra 和 verify_trials 的完整输出分别保存为 unit.txt、verification.txt、extra_checks.txt、joint_checks.txt，另需实验报告。panels 使用同级 diagnosis_39763533 中的两个历史分组 CSV。生成大包前先确保本子目录已提交。ZIP 随附驱动、冻结效果对照、相关历史记录和本轮数据。原物理仓库、编译环境及全部历史压缩包需沿用原项目。

## 新抽样的复核面板

原中心区开发结果可见后，针对直接优势对照新增一次复核。只取已冻结的直接优势策略和 v15，两组均从原初态执行完整飞行。以 PCG64([2026122201,3,0]) 产生目标，以 45315000 至 45315119 作为 L2 场景种子。采样范围和分布沿用 center17，目标与场景种子均不与前 280 个配对重复。事前保存 replication_design.json，主要报告成功率配对变化，辅助报告平均回报和失败。没有重新选择门槛，不与开发结果合并，不取代原采纳条件。该面板不再作为后续独立测试使用。

```text
python -B -m joint17.replication seal
python -B -m joint17.replication run
python -B -m joint17.replication verify
```

原开发集上两种方法同为 102/120 后，单独封存一个补充对照。只用相同的新抽样场景，运行已经冻结的历代修正中位数方法，没有依据新面板更改任何权重或门槛。其口径为二次诊断。请在 report 之前完成下列命令。

```text
python -B -m joint17.replica_median seal
python -B -m joint17.replica_median run
python -B -m joint17.replica_median verify
python -B -m joint17.report
```
