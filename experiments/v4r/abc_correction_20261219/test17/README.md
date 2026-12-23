# Center17 复核实验

本目录对应研究分支 research-center17-test-20261223。控制版本为 99a44dd97b45c8d5096a2cfa5c774404bd294d9d，底层飞行工程为 dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd。需要本工程已有的 ARS17、Early17、Gates17、Center17 物理配置、气动库、代理模型和认证执行环境。结果包包含本次变更、冻结的策略与预测参数、运行清单及逐次飞行，不重复打包整套外部物理环境。

## 研究问题

1. 只在连续请求 0.2 档时提高对现有可行几何的保留倾向，能否降低切换代价。
2. 基于在线误差预测按需启停 0.2 档的附加排序，能否保留收益。该比较同时改变启用时间、风险条件和迟滞，无法单独归因于推迟启用。
3. 对航程偏短且末速偏高的场景，初始升力、零档排序、分段计划参数及后段制动能否恢复任务。重点考察同一条轨迹同时满足两项容差的情况。

## 文件与入口

- design.py 定义四个诊断案例、14 个附加案例、旧组以及 120 个新目标各两个 L2 场景。新抽样种子为 2026122343。参照组 ref 沿用零档新排序，仍可变构。w2 另在 0.2 档重排，keep 在连续 0.2 档时提高当前几何的保留阈值，gate 按风险启停。energy 采用筛选后冻结的联合方案。计划级动作仍经过原幅值、增量和档位限制。
- engine.py 调用原飞行仿真，并验证配置身份、策略前向、观测、指令、认证和终点判定。没有训练新网络。
- run.py 先执行 4 × 150 次强制探查，再执行 18 × 7 次开发对照。shortlist 按四例的命中、回报、误差、切换与编号排序，并按终点去重。freeze 要求核心组至少增加一例命中，18 例无新增丢失、无中断或越限且回报和提升。切换次数用于打破部分并列，无切换硬上限。未参与拟合的 240 个新场景用于同分布复核。没有使用正式测试集。
- job.sbatch 和 inside.sh 记录原始云端入口。首作业因并发小文件写入等待，在全部 96 条首批记录可读后停止。resume_io.py、inside_resume.sh 和 resume.sbatch 记录一次性续算流程。云端三个文件位于部署目录的 resume17 子目录。续算先核验实验身份、冻结方案和每条可读记录，再只调度缺失项，由主进程集中写出归档。两次作业使用相同物理配置和控制逻辑。入口绑定历史作业号和空目录保护，不应原地重复提交。
- extract.py 核验传输哈希并限制解包路径。audit.py 对每条原始记录重新校验，对历史基准执行精确对照。paths.py 按每步实际状态、构型来源与目标、认证升力计数不同轨迹。mechanisms.py 复算保护来源并比较切换事件。stats.py 按目标整组配对重采样，保留同目标的两个扰动。figures.py、html_report.py 和 package.py 生成图表、离线报告和归档。

## 离线复查

在本项目原有 Python 环境中从父目录执行。ARS17_ROOT、EARLY17_ROOT、GATES17_ROOT、TEST17_ROOT 需分别指向相应实验的输出目录。TEST17_ROOT 的上级保留各批传输 tar，历史完全复现比较还需 Gates17 的 confirm/output 记录。只查阅实验不需要重新仿真。

```bash
python -B -m test17.checks -v
python -B -m test17.test_audit -v
for tag in probes controls reference prior replication; do
  python -B -m test17.audit "$tag"
done
python -B -m test17.mechanisms controls
python -B -m test17.mechanisms tiers
python -B -m test17.paths
python -B -m test17.stats
python -B -m test17.figures
python -B -m test17.html_report
```

旧组和特选案例已用于诊断，不能作为独立测试。不同方案重复跑同一扰动只增加计算次数，不增加独立样本。若联合调节未触发，该策略完整执行路径严格等于 ref，统计直接使用已验证的 ref 结果。cases.csv 的 simulated 列区分是否另飞。种子 17 的结果只支持该冻结策略与该任务区域的判断。