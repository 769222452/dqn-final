# 300 s 最大航程重训：仅更换为 2089 构型允许库

用户于 2026-12-04 明确取消增量 CL 试验，要求只换成剔除两构型后的库，其他不变。本版本基于原绝对 CL 提交 `30cd9f55bb54c98c73225febe957785c12ccd7fe`，不继承增量 CL 的网络、累积状态或闭环标签改动。

## 唯一实验变量及必要身份适配

原 F8D2000B 文件仍保留全部 2091 个构型和原始索引；允许名单恰好排除 **F8D_01351、F8D_00081**，实际可选 2089 个。`ladder_00081` 是不同构型，保留。

原初始构型 01351 被移除，因此在同一名义初态、CL=0.025 下，按原等升力最小压差阻力规则选出共同初始构型 **F8D_01412**，证据见 `start_geometry_selection.json`。固定组保持 01412，允许变构组可选全部 2089 个。教师、模型元数据、运行身份和实际飞行记录都检查允许名单；不修改原始数据库哈希来冒充不同原始表。

## 保持不变

- 独立 300 s 最大水平航程任务；初态、奖励、终端门槛、动力学、原压力气动插值和全部约束不变。
- 原 19 档**绝对 CL**、12 s 策略决策、3 s 认证执行、8 s 变构过渡和锁定。
- 双阶段 OCP 代理、后置校正、30 s 前视、0.1 s 独立审计、真实 OCP 接管和原备用规则。
- 直接调用原 `rollout_improvement.training.train`、`rollouts.dispatch`、`ChainPolicy`，网络输入、五网络集成、16×16 隐层、反事实开环续飞、候选门槛和早停规则均不改。
- 七种子 17、23、41、59、83、97、101，原固定/变构两组，最多 80 轮。冻结全部策略后，按原名义初态与 40 个留出高度/速度初态评价，包含原常值基线共 656 条。没有增量 CL 组，也不额外建立新对照。
- `protocol.json` 的 training、surrogate、evaluation、resources、modes、seeds、task_definition 等字段与原版逐项完全相同，自动化测试对此作严格断言。

## 从头训练

重新生成 1500 个真实 Pre/Post OCP 标签并拟合代理，通过原资格检查，再完成两组各一次完整认证飞行后启动 RL。旧 2091 代理、权重与运行缓存不能静默复用。

代理教师仍使用此前开发轨迹 0～300 s 的物理状态。若其 source/target 属于被剔除构型，按该状态 Mach/CL 的原最小阻力规则重选允许构型；保留原上下文、替换字段、新上下文，并明确标记为合成上下文。所有教师目标重新求解，不能把重选后的上下文称作已经实际飞行的轨迹。样本分割、数量、资格门槛不变。

## 执行与产物

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B experiments/conference_300s_2089/run_pipeline.py \
  --protocol experiments/conference_300s_2089/protocol.json \
  --scenarios experiments/conference_300s_2089/scenarios.json \
  --source-results /absolute/path/to/development/results/full \
  --out runs/conference_300s_2089_20261204 --workers 48
```

48 CPU、128 GiB；同时两个训练、各最多 24 worker，教师及最终评价最多 48 worker，内部数值线程为 1。Slurm 7 天为原调度硬上限，不是预测耗时。测试或资格失败停止，真实物理失败保留；结束退出分配，不保留空闲计费作业。

证据包含逐步状态、请求及实际 CL、构型过渡、认证和 OCP 记录、原始失败、全部反事实标签、每轮候选、训练状态、完整冻结权重、逐案例泛化和报告。`report/REPORT_ZH.md`、CSV、PNG、PDF 使用原分析接口。

取消的增量作业 39304747 从未获得 CPU 分配。原 2091 作业 39301884 的结果和检查点保留，作为不完整历史试验，不冒称完成泛化。V4R 作业属于另一个实验，不受此更换影响。新旧输出目录完全分离。
