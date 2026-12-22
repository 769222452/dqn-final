# Center17 相邻档位反事实学习试验

本目录在中心区第 15 代冻结网络上做一次有限动作集合的策略改进。另有一个修正网络训练对照。两者独立评估，避免一边换基准一边复用原有标签。结果均为探索性试验。

## 边界与采纳

- 物理代码固定在 dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd，历史入口基线 6103932f206915c100d8801f19efa53eaf5f4e28。保持种子 17、L2、六档、2091 个构型、8 秒过渡、1200 秒任务、原 3 秒执行、12 秒决策和 48 秒修正。沿用 center17 关闭真实 OCP 接管和前视的配置。全程认证、约束审计、代理及后置校正保留。容差 5 km 和 25 m/s。
- 每个训练任务从 v15 开始。在 48 s 及以后的计划更新点，首次连续 w 距相邻两档分界不超过 0.02 时触发。仅比较保留原档及跨过最近分界的一档。只替换一个 12 s 请求，保留原升力增量和网络计划记忆。此后按冻结 v15 在实际新状态闭环续飞。本试验不允许在其他时刻或其他方向补选动作。未触发的任务仍计入分母，未评动作无标签。
- 父分支与备选分支从同一个完整状态出发。激活前记录状态摘要，检查复制的扰动场、估计器、变构状态、计划记忆、执行历史、认证统计和分支前缀。首三个训练任务中触发的还做不干预续飞对照。每个 worker 逐条执行，清理上条轨迹的认证缓存。训练目标为原始终局 G 的配对差，无奖励塑形。
- 原 120 个训练场景内做 5 折按场景留出预测。每折仅以拟合折计算归一化、训练 5 个单隐层网络和岭回归。每个网络 12 个隐单元，150 次全批量 Adam 更新。使用五网平均预测减总体标准差，超过 0.01 才换档。该分歧项并非置信下界。在线选择只读取当前状态、原计划的当前请求和预测信息。终点证据只用于构造训练标签与事后审计。
- 学习后先冻结网络、标准化和配置。在原 40 个内部验证任务和 120 个开发任务上都完整飞行。即使内部验证未通过，也只按冻结方案一次性完成开发诊断，禁止据此重新调门槛。两组都要命中数净增、平均回报提高、无新增失败或物理越限才采纳。拒绝后默认控制器使用原 v15。开发集已经被用于发现问题，不能作为独立测试。
- 验证和开发任务与训练集隔离。40 例内部验证曾用于历史 DAgger 早停。五个拟合种子组成一个集成，不能解释为五次独立的端到端训练。岭回归的比较限于训练内折外配对。一个触发点、一个邻档的试验不代表全动作空间的价值上限。

## 修正网络对照

audit.py 读取 15 轮历史数据，在同一批 14400 个内部验证状态上交叉评估各版修正网络。归一化与权重交叉交换仅用于归因。retention.py 在既有 43198 条合格训练修正样本上比较原拟合、权重热启动和热启动加保留损失。映射第一层时同时变换权重与偏差，保留旧网络在新尺度下的函数，并在训练前做数值一致性检查。只有当前活跃阻力分量且旧取档匹配可执行教师取档时才加保留损失。保留项与对应的原始平方损失等权。该约束可降低对原决策的扰动，可能同时保留教师的错误。

head_eval.py 只在 40 例内部验证上单独评价热启动加保留项。它使用 v15 初始计划和新修正网络。admission.py 另做按内部验证历史选模的回放。两者均不自动替换线上策略。

## 运行

在本目录上级执行。环境变量 LABEL_SRC 指向原始物理仓库，ADJ17_ROOT 指向独立运行目录。它与 center17、gen5、gen15 三个历史归档目录平级。使用原虚拟环境和已编译物理运行库，模块导入路径应与历史中心区实验一致。新实验使用空目录或身份匹配的本次断点。

```text
python -B -m adjacent17.audit
python -B -m adjacent17.baseline
python -B -m adjacent17.admission
python -B -m adjacent17.retention
python -B -m adjacent17.order_sensitivity
python -B -m adjacent17.rollout prepare
python -B -m adjacent17.rollout sample
python -B -m adjacent17.test_adjacent
python -B -m adjacent17.rollout train
python -B -m adjacent17.advantage
python -B -m adjacent17.evaluate hold
python -B -m adjacent17.evaluate dev
python -B -m adjacent17.head_eval
python -B -m adjacent17.effects
python -B -m adjacent17.opportunities
python -B -m adjacent17.coverage
python -B -m adjacent17.learning_audit
python -B -m adjacent17.verify_controller
python -B -m adjacent17.plot
python -B -m adjacent17.case_trace
python -B -m adjacent17.postflight_checks
python -B -m adjacent17.report
python -B -m adjacent17.package
```

训练对、内部验证和开发评估都按案例单独落盘。完整性检查失败会中止，已有结果不覆盖。只用存档重建结果时，先检查原始文件摘要。使用 controller.AdjacentStudent(env) 可按采纳结果运行，指定 diagnostic=True 可显式复核被冻结的候选。部署和验证使用同一邻档选择函数、特征与覆盖函数。对照实验未进行多轮策略迭代或最终测试。

## 审计依赖

order_sensitivity 只用历史聚合数据重新拟合，固定初始化，仅改变小批次样本来源，用来描述拟合波动。coverage 使用同级 diagnosis_39763533 内已核验的三份历史开发诊断 CSV，按原 v15 配对。它和 opportunities、learning_audit 都不参与采样、打分或模型选择。后者将训练集拟合表现与场景折外表现分开记录。verify_controller 检查冻结策略可以重新加载，并在完整执行链上重放诊断模式及当前默认策略。

打包前请保存测试运行的标准输出与错误输出到独立运行目录 tests.txt（初始测试）和 validation_checks.txt（飞行后检查），编码均为 UTF-8，以及确保本目录代码已经提交。归档可用于独立查看原始配对、冻结模型、统计、模型版本和全部新增代码。历史训练归档、原程序和气动数据库为外部依赖，完整重训仍需对应版本的历史目录与物理仓库。报告所需图表在完整配对生成后由 plot 模块绘制。各分析可在数据齐备后独立运行。
