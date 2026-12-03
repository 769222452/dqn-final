# V4R：24小时独立工作量协议

本入口实施 `experiments/v4r/PROTOCOL_24H.md`。旧 `v4r_full.yaml`、原协议、旧输出和旧云作业不变。本次代码交付不代表已经训练出新策略，也不自动申请云资源。

## 改动

- `aero.py`：先取当前Mach区间，再索引构型；准确识别完整有序库。固定构型只做锁定行的原38次二分，并保留全库单调性检查、异常顺序和子集路径。未使用C求逆原型或近似缓存。
- 新配置：种子17，五成员集成；变构/固定交替各最多3轮。每轮64独立场景、1目标、1时刻；F/M各32，覆盖25宏时刻。保留原256训练、256采纳全集和完整6/31动作表。
- 新测试：预注册场景25000–25063，64场景×2目标×6方法。旧1024案例及五种子完整协议继续严格检查。
- 新整数界提前拒绝：持久化证明、取消排队任务、排空在跑任务；未跑案例不计失败。排空中的工程异常单独记录，不能在恢复时变成正常拒绝。
- 新预算：总24h，训练最晚18h，至少预留6h测试/排空/报告；每轮先按目标机实测成本审查预算。无采纳也可冻结原父策略完成测试；无预算则明确不完整。没有旧pilot通过后自动扩规模的路径。
- 资源按Slurm、cgroup祖先限额、affinity取交集；每worker内部数值线程为1。

全2091构型、固定锁形、1200s、8s过渡、48/12/3s决策与执行、原积分/审计、真实OCP、30s前视、扰动、约束、奖励和接受门槛保留。采样工作量变化属于新实验协议；不能把它称为旧全实验的完全等价加速。

## 目标机准备与短测

在独立Linux工作目录中，确认代码干净、Python 3.11与GCC可用。使用原锁定依赖环境；必要时：

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-v4r-lock.txt
export PYTHONPATH="$PWD/src"
.venv/bin/python -m target_rl.v4r doctor --config configs/v4r_24h_full_physics.yaml \
  --out runs/v4r_day_20261203 --cpu-budget 48 --workers 48
```

气动内核回归测试从Git对象读取冻结基线 `2b8139d2b9cf0fa195fbb71805d4024ae887a8d9`；工作目录须保留该祖先，不能只上传无历史源码压缩包。可先执行 `git cat-file -e 2b8139d2b9cf0fa195fbb71805d4024ae887a8d9^{commit}` 检查。

在已经申请的48CPU/128GB作业内，下面只完成必要工程检查和一次请求并发档位的测量，不训练：

```bash
PY=.venv/bin/python CPU_BUDGET=48 WORKERS=48 THROUGH=benchmark \
  OUT=runs/v4r_day_20261203 bash scripts/run_v4r_day.sh
```

检查 `stages/engineering.json`、`stages/benchmark.json`、`day_benchmark/` 和 `day_forecast.json`。两权限测普通完整飞行、早/中/晚后缀、strong PC；保存原始轨迹、OCP/墙钟预算事件与RSS。串行/并发终点不一致即停止。这个短测只覆盖有限开发场景，不能证明任何负载下全部路径一致。

## 正式运行与恢复

审查目标机测量通过后，在同一代码和资源设置下执行：

```bash
PY=.venv/bin/python CPU_BUDGET=48 WORKERS=48 OUT=runs/v4r_day_20261203 \
  bash scripts/run_v4r_day.sh
```

也提供 `scripts/v4r_day.sbatch`（48CPU、128GB、24h），在仓库根目录用平台自己的分区/账户参数提交，例如 `sbatch -p <已授权分区> scripts/v4r_day.sbatch`。脚本退出即释放本Slurm作业资源；不声称管理平台其他独立租用资源。此交付未执行sbatch。

重新执行同一条正式命令即可核验并恢复；`THROUGH=report`也是默认。已完成阶段只读核验，不能因改代码、资源或配置而复用旧身份。短测已经花费的墙钟和核时计入同一预算，不因重启清零。强杀导致 `budget_state.json.active` 未结算时拒绝自动续跑，需要根据调度记录核查，禁止手改身份或清零预算。

达到软截止会停止新轮、排空、冻结最后合法策略并测试。正在进行但未通过完整门控的候选不能部署。达到总提交截止或SIGTERM时先排空并留存 `day_status/*.json`；测试未全完成不发布完整成功率。`BUDGET_INFEASIBLE` / `INCOMPLETE` 返回退出码2；工程异常非零退出；无采纳但六方法测试完整可正常报告 `NO_ACCEPTED_IMPROVEMENT`。极端真实OCP长尾不保证35分钟内排空，Slurm最终时限仍有效。

## 输出与验证

- `identity.json`：源码、资产、配置、工作量协议、场景、模型与资源身份。
- `day_workload.json` / `day_forecast.json`：冻结分配及参考计数、目标机测量后的条件预算。
- `rounds/`：每轮采样、完整表消费、网络、覆盖、排序/负选诊断、完整或确定性拒绝门控。
- `training/`：原始快照、完整反事实标签、每项物理尝试、父/候选门控缓存及提前拒绝证明。
- `policies/`：两权限最终合法冻结策略；无改进则合法原父策略。
- `evaluation/`：全部768测试飞行和gzip轨迹；`day_status/`记录不完整或工程失败，保留未完成集合。
- `V4R_DAY_REPORT_ZH.md/json`：完整分母、失败分类、误差/切换/成本、逐轮诊断与场景聚类配对区间。一个训练种子的限制明确保留。

本机有界物理验收（不训练、不测试正式独立集）：

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.venv/bin/python scripts/validate_v4r_day.py --out runs/v4r_day_kernel_validation
```

新输出目录独占创建。固定/变构各原版与新版完整1200s，全部truth/nominal审计、构型、约束、认证/OCP记录逐项比对；只排除脚本列出的计时字段，并保留原始gzip。另执行一次受控真实双OCP接管。不能将本机单进程时延直接转换成云端48worker吞吐。
