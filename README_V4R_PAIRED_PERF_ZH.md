# V4R 固定与变构配对实验提速版

对应 [Adaptive17 实验入口](experiments/v4r/abc_correction_20261219/adaptive17/paired_inside.sh)。代码版本为 `7b029e93245ec25a95950ee01067848566330923`，以配对实验驱动 `77a8899` 和独立认证代码 `8a226cd` 为基线。该分支保留这两份提交的历史。已经启动的云端实验仍使用原驱动。

## 使用范围

保持种子 17、两组独立训练、同一套目标与 L2 场景、1200 s 任务、3 s 执行、8 s 变构过渡、48 s 计划校正、航程和末速容差 5 km 与 25 m/s。沿用这组配对实验的既有开关，30 s 前视和真实 OCP 备用关闭，保留两阶段代理、后置校正、独立审计和原有失败分类。没有修改控制器、训练采样、模型采纳门槛或测绘分母。

| 设置 | 默认值 | 用途 |
|---|---|---|
| `ADAPTIVE17_AERO` | `reference` | `reference` 使用原实现。选 `checked` 时逐次比较原版与 C 内核的数组类型、形状和每个字节，返回原版数组。选 `native` 才会在全库查询中直接返回 C 内核结果。 |
| `ADAPTIVE17_VERIFY_WORKERS` | Shell 入口 3，Python 入口 1 | 取 1 至 8，受任务分配和进程亲和性限制。1 为串行。只用于证据复核。 |
| `ADAPTIVE17_OPEN_REVIEW` | `full` | `full` 完成完整回放后进入测绘。`defer` 先核验 OPEN 清单、文件哈希和冻结模型链，逐轨迹回放待补。 |

变构组加速 [全库等升力反求和升力外包络](experiments/v4r/abc_correction_20261219/adaptive17/fast_aero.py)，保留 2,091 个构型、原始顺序、PCHIP、38 次二分和原有选形平局处理。过渡期小集合仍用原函数。固定组仍将构型锁定为 1262，不依赖全库反求来获得加速。按进程加载的只读表会增加内存占用，部署前应检查每进程峰值和主机余量。

复核按已归档的 ZIP 块并行，主进程校验分块、任务全集、模型、顺序和汇总摘要。子进程沿用原有逐条验算函数。仅在完整回放通过后，才写入与 `complete.json` 摘要绑定的同级文件 `*_open.verified-<sha256>.json`。中心区和最终地图的验证都保留。选择延后时日志会打印 `OPEN_REPLAY_PENDING`，仅有 `VERIFIED_PAIRED_MAP` 不代表训练回放已经通过。

## 部署

1. 保持服务器上独立的物理源码检出目录 `deployment/pair48_cert_8a226cd` 固定在 `8a226cd23fa53c60ba52d5da9e06aae24ee915c4`。保留原来已经核验过的 Python 3.11 运行时、编译器、数据、代理和 rootless 启动脚本。
2. 在新分支的 `experiments/v4r/abc_correction_20261219` 目录打包，仅从当前提交取文件。用新的空目录解压到原部署目录下。Windows 本地小测建议用短输出路径，归档块名称本身含 64 位哈希。
3. 在目标环境建议先用 `checked` 和原模式做配对小测。正式跑新实验时显式设置 `native`。不同模式、编译产物、源码或预检身份必须采用独立实验目录。不能把新驱动直接覆盖到旧实验后续跑。切回原实现只需在另一套空目录内选择 `reference`。
4. 下面给出沿用现有集群布局的例子。命令不提交作业。预检时只编译一次，运行时会校验库、源码、编译参数、平台和依赖版本。在每个阶段和进程池的入口核对身份。缺失或版本不一致时会停止，不会自动换成另一个内核。

```bash
# 在实验驱动源码目录。OUT 为新的本地打包目录。
set -euo pipefail
ARS17_ROOT="$OUT/unused" EARLY17_ROOT="$OUT/unused" python -B -m adaptive17.seal "$OUT"

# 在集群已解压的新实验目录。变量须传递到同一容器环境及 Slurm 作业。
export ADAPTIVE17_AERO=native
export ADAPTIVE17_VERIFY_WORKERS=3
export ADAPTIVE17_OPEN_REVIEW=full
arm=morph  # 固定组使用 fixed
D="$PWD"
R="$D/../rootless_exec_v2.sh"
C="${D}_${arm}_center"
sha256sum --quiet -c adaptive.sha256
bash "$R" bash "$D/adaptive17/paired_inside.sh" check "$arm" 48 >"check-$arm.log" 2>&1 &&
sha256sum adaptive.sha256 "check-$arm.log" "$C/identity.json" "$C/panels.json" >"check-$arm.sha256"
sha256sum --quiet -c "check-$arm.sha256"
```

预检日志中 `PAIRED_RUNTIME` 应显示指定的模式和编译摘要，`PAIRED_CENTER_READY` 应显示中心面板摘要。正式任务沿用 `adaptive17/paired_job.sbatch`，48 核时沿用 48 核与 96 GB 内存参数。若此前选择 `defer`，在相同环境运行 `bash "$R" bash "$D/adaptive17/paired_inside.sh" review "$arm" 48`，最后的 48 指原训练身份中的核数。该入口只做完整复核，不触发飞行或拟合。

## 本地验证

[实测记录与哈希](experiments/v4r/abc_correction_20261219/validation/paired_speed_20261228/validation.json)仅含计时和摘要。不同负载、指令集、编译器、数值库与文件系统都可能改变计时。速度变化还可能影响依赖墙钟预算的路径。以下测量不能直接换算成 48 核整轮用时。

| 对照项 | 原实现 | 提速实现 | 比较条件 |
|---|---:|---:|---|
| 变构，完整命中 | 46.56 s | 22.43 s | 400 步，9 次构型切换 |
| 变构，物理越限 | 8.95 s | 5.36 s | 73 步，保留失败 |
| 变构，学生飞行并标注 | 56.41 s | 38.45 s | 25 条标签，复用第一行场景 |
| 固定，完整命中 | 23.28 s | 24.10 s | 原始固定选形路径 |
| OPEN 第 5 轮 320 条已归档记录，7 块 | 31.06 s | 冷启动 43.71 s，复用 13.14 s | 3 个复核进程，三次完整结果摘要一致 |

小样本飞行仅比较拟合集，去掉计时字段后逐条比较规范化的轨迹、请求、计划、标签、初始构型和结果哈希。表中各行有重复任务，不能作为独立样本计算成功率。早期独立原型中 11 对变构飞行合计 423.26 s 降到 236.24 s，约 1.79 倍。原型数据与本表不合并。新分支通过变构 21 项、固定 26 项和认证 26 项测试，两组测试包含相同项目。部署包从 Git 对象生成并逐文件回读，固定与变构预检所得的中心任务面板摘要相同。

另用提交 `7b029e9` 生成的部署包走了一遍测绘入口。独立的 1 例冒烟检查中，原模式用时 47.53 s，提速模式用时 26.37 s，两边均命中、切换 19 次，25 次计划输出、最小约束裕度和保留的执行结果字段一致。该案例不计入正式测绘结果。两个输出目录含不同的实验身份和带计时的轨迹摘要。

## 复现与验收

保持与 `paired_inside.sh` 一致的环境。下列小测只接受 L2 的 `fit` 清单，`POINTS` 是包含 `case` 和 `split` 的 JSON 数组，`MODEL` 为相应组的配对策略，`TMP` 为空目录。每种模式单独启动进程。

```bash
export ADAPTIVE17_KERNEL_DIR="$TMP/kernels"
python -B -m adaptive17.fast_aero "$ADAPTIVE17_KERNEL_DIR"
for engine in reference checked native
do
  ADAPTIVE17_AERO="$engine" python -B -m adaptive17.paired_probe run \
    "$POINTS" "$TMP/$engine.json" 1 4 --model "$MODEL"
done
python -B -m adaptive17.paired_probe compare "$TMP/reference.json" "$TMP/checked.json" "$TMP/native.json"
```

在新输出目录加入 `--labels` 可测学生重标注，改用 `--teacher` 代替 `--model` 可测教师。固定与变构都要单独测试。正式采用前还要在目标 Linux 节点检查长尾、超时、内存、断点续跑和多轮采纳结果。若发现差异，保留原始失败记录并回到原模式排查。
