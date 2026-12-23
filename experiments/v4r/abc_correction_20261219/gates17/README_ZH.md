# Gates17 配对研究

本目录是对 Early17 的独立实验扩展。提交 2f986d63559c18e496e825445a9c5f6b7b2b1d3d 固定了仿真端实现及补充的线性预测头。初始策略为同一份冻结的 ARS 种子 17。没有更新神经网络、读取正式测试任务或改变生产控制器。

## 依赖与复核

依赖上一级实验的 center17、ars17、early17 及原物理工程 dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd。沿用上级实验环境，ARS17_ROOT、EARLY17_ROOT 指向已完成的两个历史输出，GATES17_ROOT 指向本实验输出。代码在 Windows 端以项目原 Python 环境运行，外部工程目录通过 LABEL_SRC 和 PYTHONPATH 提供。将当前实验的父目录作为工作目录。

1. 使用 python -B -m gates17.checks -v 检查规则、模型、样本隔离及边界。另在独立诊断目录通过 python -B -m gates17.checks smoke 对 8 条飞行做端到端复核。同平台与旧程序一致，跨平台浮点末位可能不同。
2. calibrate 仅以历史训练组 base 和 a04 的飞行记录生成 heads.json。为 25 个时刻分别拟合两条参考轨迹的终点误差。已有冻结文件随代码提供。static_levels 和 diagnose 分别做名义档位查询与旧数据预测复核。
3. 云端部署依赖已校验的上级封存包。bundle 生成增量包，inside.sh preflight 生成身份清单。job.sbatch 运行 96 工作进程的单作业，正式结果目录已完成时拒绝再次执行。若需另做实验应分配全新路径。
4. 取回的每个 tar 用 extract 校验与限路径提取。在已提取的数据上按 anchors、fit、dev、fresh 的顺序运行 python -B -m gates17.audit 阶段名。完成调度账单、最后一个包及全部收据核验后依次运行 gates17.stats、gates17.cases、gates17.figures diagnostic、gates17.figures。diagnostic 指子命令。报告文本由本轮观测人工撰写，html_report 内嵌本地图。package 整理本次增量源码、冻结模型、调度证据、原始飞行、分析文件，主物理工程与两个历史工程需按各自版本取得。
5. 独立查看证据包时读取 manifest.json，检查 members 中每个 ZIP 条目的 SHA-256，再以 results/receipts 的 sha256 核对 results/flights 的各条原始压缩记录。results/review/comparisons.csv 中的 improved、lost 和区间相对 ref 列，changed_shape 为实际目标构型序列发生过变化的案例数。非零档未请求时跳过重复仿真，明细在 singleton_pairs.csv 中标为 actually_run=0。

## 解释边界

zero 为只在零档请求时使用新排序，整个飞行允许使用原六档和变构。w2 到 w10 仅额外改变某一档。all 同时改变六档。legacy 对应上一轮只允许启动一次的策略。long 改变同一次选择里的完全并列时长处理。seven 和 dense 是另外两条允许退出后再次启用的反馈规则，分别在 7 与 25 个时刻允许更新。guard 仅按开局预测触发初始升力调整。highold 与 highnew 是训练组的强制高档压力测试，48 秒后解锁首段计划，后续保留计划记忆。统计时不与正常飞行混合。

每次命中需完整飞完 1200 秒且满足原约束，航程误差绝对值不超过 5 km，末速误差绝对值不超过 25 m/s。新复核组按目标成对重采样。若所有配对都未改变命中状态，经验自助区间会退化到零，这不能证明实际差异严格为零。各项对照共用同组任务，不能当作更多独立样本。

## 后续独立复核

主实验完结后在提交 78b2f57 冻结 confirm.py、confirm.sh、confirm.sbatch，采用另一批 120 个不同目标，每个目标配两组新的 L2 初态和扰动。此阶段开局仅评估一次，预测航程超出目标 5 km 以上时选择 guard，其余选择 w2。guard 对应初始升力向平衡值偏移一半且仅用零档新排序。w2 对应不改初始升力、同时对零档和 0.2 档使用新排序。

确认作业单独部署，未在原作业目录续写。主臂 zero 与 route 对每个场景各执行一次，route 走 guard 时，另补一遍 w2 以完整比较。对照 guard 在不触发时与 zero 按构造相同。get_confirm 和 confirm_check 在本地分开提取和核验。results/review/confirm_cases.csv 中的 storage 标记实际引用的飞行文件，在包内 confirm/flights 下。条件调整与全程 w2 在单个场景至多取一个，不能叠加两个方案的救回数量。
