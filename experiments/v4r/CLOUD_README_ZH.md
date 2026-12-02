# V4R 云端执行说明

## 当前交付状态

本分支提供 V4R 实现、冻结协议、配置、测试和可恢复的统一入口。开发机测试和少量认证链烟测不能代替目标 Linux 服务器的负载门、pilot 或独立测试。结果必须以运行目录内的 `stages/*.json`、原始 job/飞行证据和最终报告为准。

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

确认 doctor 输出后在 Linux 目标机启动或续跑同一命令：

```bash
export PYTHONPATH="$PWD/src"
nohup .venv/bin/python -m target_rl.v4r run \
  --config configs/v4r_full.yaml --out runs/v4r_full \
  --cpu-budget 64 --workers auto --resume --through report \
  > runs/v4r_run.log 2>&1 &
```

进程意外退出后，用完全相同的源码、配置、环境和命令继续；不得改实验身份。`status` 只读显示阶段状态：

```bash
.venv/bin/python -m target_rl.v4r status --config configs/v4r_full.yaml --out runs/v4r_full
```

单入口自动顺序推进 `engineering/benchmark/probe/pilot/train/evaluate/report`；pilot 未通过会停在 `INCONCLUSIVE`，不自动扩为五个种子。`--through` 可在指定阶段暂停以审核中间证据。可选 `--max-wall-hours`、`--max-core-hours`、`--max-disk-gb` 只控制断点暂停。全局 CPU 限额同时约束全部仿真 worker；选定 worker 数由目标机 benchmark 实测，不能把 64 核或一晚完成当作已验证事实。

## 证据与恢复

`runs/v4r_full` 保存 doctor、完整 split manifest、阶段状态、预算检查点、前缀快照、每个宏动作的终点标签和尝试记录、每轮冻结策略及 train/accept/test 的整条飞行结果。正式 test 的完整认证轨迹为压缩 JSONL；不完整 gzip 或缺最终 `outcome` footer 不能视为完成。原始失败和 orphan 文件保留。文件/父策略/快照/动作/候选/工具链身份不一致则拒绝复用。移动运行目录时使用整个目录，保持相对路径结构。

本实验保留全对可变构和线性系数混合的研究模型假设。主训练不使用 GPU；大型计算在认证飞行。`doctor` 报出的 336000 是替代后缀理论上限，真实耗时须以目标机分层 benchmark 给出的吞吐、p95/p99、内存及超时率估算。
