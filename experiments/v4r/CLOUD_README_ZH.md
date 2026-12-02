# V4R 云端执行说明

## 当前交付状态

本分支提供 V4R 实现、冻结协议、配置、测试和可恢复的统一入口。R1–R6 上云阻断项已修复；干净本机源码提交 `5689d5f` 的完整 engineering 已通过（175 passed、1 skipped，受控真实 OCP 接管及固定/变构两条 1200 s 认证飞行）。GitHub 上等价源码提交 `aa4145d` 与本机验收提交具有相同代码树 `85c8b52442b52dc31ab3b7ccfb65aa154f017b0a`。本记录之后的纯文档提交会改变 Git 提交身份，目标机须以最终提交重新冻结身份。目标 Linux 的负载门、pilot 和独立测试仍未执行。结果以运行目录内的 `stages/*.json`、原始 job/飞行证据和最终报告为准。机器可读状态见 `READY_FOR_CLOUD.json` 与 `LOCAL_BLOCKER_REPAIR.json`。

| 项目 | 修复内容 | 当前验收边界 |
| --- | --- | --- |
| R1 工程异常 | 证书完整性、程序及非有限错误不能转成 `G=−4` 科学标签；各认证结果进入统一终态验证，训练/评价 job 的工程异常保留来源并阻止同身份静默重试 | 针对性异常注入及本机完整 engineering 通过 |
| R2 运行身份 | 在建身份、初始化核心和启动 worker 前规范有效环境；冲突的显式覆盖直接报错 | 独立进程同配置续跑及环境冲突回归 |
| R3 工程续跑 | pytest、受控 OCP、固定及变构飞行各有稳定检查点；恢复时重验原证据，不补跑成功步骤 | 子阶段中断、损坏证据回归及完整 engineering 检查点通过 |
| R4 store 首建 | 父进程在 spawn 前准备 store，并用进程锁保护首次发布 | 双进程受控交错回归 |
| R5 目标轮换 | 128 个场景按访问次数轮换 F/M 目标，冻结逐轮采样清单 | 12 轮确定性采样回归 |
| R6 训练消费 | 共享物理缓存与逐种子、逐轮可消费标签分离；重验已完成轮引用的原始动作表 | 换种子/预填缓存与缺失原标签回归 |

上述均是软件修复和 Windows 本地验证，不代表 V4R 已获得学习收益或 64 核目标机负载已通过。Windows doctor、双进程配对和内存探针均不能替代目标 Linux 的分层 benchmark、内存及证据 I/O 实测；`target_server_load_verified` 仍为 `false`。

## 在目标机准备

从 `certified-v4r-api` 检出固定提交，保持干净工作树。使用 Python 3.11；系统需有 C 编译器、足够磁盘及全部仓库气动/资格/代理资产。不要复制另一平台的 `.cache/codegen`。示例：

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-v4r-lock.txt
export PYTHONPATH="$PWD/src"
python -m target_rl.v4r doctor --config configs/v4r_full.yaml --out runs/v4r_full --cpu-budget 64
```

`doctor` 逐项核对 346 项历史资产清单、全 2091 候选、实际解析配置、区域、身份、资源和任务数；完整结果写入 `runs/v4r_full/doctor/<identity>.json`。其身份是预估身份，选定并发后正式身份会重新冻结。缺文件、哈希不符或工具链不全应修复环境/补齐原始资产，不得改科学配置绕过。

确认 doctor 输出后，先用同一输出目录运行至 pilot，审核目标机 engineering、benchmark/probe 及 pilot 的原始证据：

```bash
export PYTHONPATH="$PWD/src"
nohup .venv/bin/python -m target_rl.v4r run \
  --config configs/v4r_full.yaml --out runs/v4r_full \
  --cpu-budget 64 --workers auto --resume --through pilot \
  > runs/v4r_pilot.log 2>&1 &
```

仅在目标机前述检查和 pilot 门通过后，保持同一提交、配置、资源参数、环境和输出目录，把同一命令的阶段终点改为 `report` 继续：

```bash
export PYTHONPATH="$PWD/src"
nohup .venv/bin/python -m target_rl.v4r run \
  --config configs/v4r_full.yaml --out runs/v4r_full \
  --cpu-budget 64 --workers auto --resume --through report \
  > runs/v4r_report.log 2>&1 &
```

这是统一启动与续跑入口；不另行调用旧版局部动作训练入口。进程意外退出后，以相同提交、配置、资源参数、环境、输出目录和当前阶段终点重发同一命令；不得改实验身份。`status` 只读显示阶段状态：

```bash
.venv/bin/python -m target_rl.v4r status --config configs/v4r_full.yaml --out runs/v4r_full
```

单入口自动顺序推进 `engineering/benchmark/probe/pilot/train/evaluate/report`；pilot 未通过会停在 `INCONCLUSIVE`，不自动扩为五个种子。`--through` 可在指定阶段暂停以审核中间证据。可选 `--max-wall-hours`、`--max-core-hours`、`--max-disk-gb` 只控制断点暂停，重新启动时应沿用相同限额；它们不改变物理或判据。全局 CPU 限额同时约束全部仿真 worker；选定 worker 数由目标机 benchmark 实测，不能把 64 核或一晚完成当作已验证事实。

正常 SIGINT/SIGTERM 或预算到限会在有界作业检查点保存状态；操作系统强制杀死进程时不保证当前 job 完成。重启只复用身份一致、终态及外部证据完整的结果：被中断的 benchmark 负载保留原 attempt，另起一次完整计时，不拼接两次吞吐；已完成负载直接重验复用。benchmark 工程失败会拒绝同身份自动重试，须先查看失败来源；标签中断可补缺项，训练/评价 job 已记录的工程异常也不会在相同实验身份下静默重试。孤立 `COMPLETED` attempt 若尚未发布结果，重算结果散列不同会拒绝继续，保留现场供诊断。不要删除 orphan gzip、临时证据或失败记录来制造“完成”。

## 证据与恢复

`runs/v4r_full` 保存 doctor、完整 split manifest、阶段状态、预算检查点、前缀快照、每个宏动作的终点标签和尝试记录、每轮冻结策略及 train/accept/test 的整条飞行结果。正式 test 的完整认证轨迹为压缩 JSONL；不完整 gzip、缺最终 `outcome` footer 或与结果不一致不能视为完成。复用已完成评价时会逐案例校验 gzip 和汇总，约需读取 14336 条压缩轨迹，不会重跑飞行。原始失败和 orphan 文件保留。文件/父策略/快照/动作/候选/工具链身份不一致则拒绝复用；已完成轮次还要核对消费账本的原始标签表，并回读训练与采纳完整飞行，重算保存的门槛结果。移动运行目录时使用整个目录，保持相对路径结构。

本实验保留全对可变构和线性系数混合的研究模型假设。主训练不使用 GPU；大型计算在认证飞行。`doctor` 报出的 336000 是替代后缀理论上限，真实耗时须以目标机分层 benchmark 给出的吞吐、p95/p99、内存及超时率估算。
