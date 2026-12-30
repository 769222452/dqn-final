# T6 核对与单节点复现记录

本次只在独立目录进行配对仿真，未改变正式控制器和正式训练分支。申请上限为同一时刻一份 48 核运算资源。作业使用 v6_384 队列、单节点单任务、48 个进程、每进程单线程、96 GiB 内存。任务按空闲进程领取。运行脚本检查 CPU 亲和性和原生内核后启动。发生异常即停止发放新任务并退出，Slurm 关闭分配，不保留交互节点。排队时不等于占用 48 核。实际使用及计费以平台账单为准。

## 分工

- 保留的 Windows 训练记录使用原来的二进制内核。旧记录重放、从快照恢复和只删除回报头的开发消融仍在同一环境，便于对每个动作及状态做逐项一致性检查。
- Linux 只在独立目录加载同一物理源码、教师、P、种子 17 的学生、开局蒸馏和新策略。两边使用同一份全 2091 构型计算内核源码，保留原编译选项中禁用快速浮点和禁用乘加融合的设置。平台动态库分别校验，不能混用。所有研究飞行沿用当前已冻结 P 的执行选项，真实备用 OCP 和 30 秒前视均关闭，独立审计未关闭。
- plan.json 内 binding 保存冻结研究模型的原始来源。平台、实际内核、Python、NumPy、SciPy、云端驱动、完整包摘要见同文件 platform 字段。原始轨迹由包含平台的计划 SHA-256 和对应任务键标识。Windows 与 Linux 的原始快照和缓存不会混为一个编号。
- 跨平台核对使用已完成的普通开发集 16 个目标，按原学生、全程教师和强规则的命中组合轮流取样。它有意覆盖胜负不同的情形，只检查平台一致性。每个目标三条从零开始的仿真。检查 48 组跨平台记录的终止状态、成功、物理越限、变构次数、逐步选择、执行通道、认证离散结果，并要求回报、末端误差与最小裕量的绝对差不大于 1e-6。该阈值用于比较两个平台的数值。飞行成功判据始终保持不变。
- 主确认只读取先冻结的 confirm.json。1088 例主确认、336 例专项与 963 例历史复核，分别从零执行 I、T、J。另 166 例旧教师独赢属于原拟合分区，需在 Windows 按模型权重完整重飞并检查与原有对应分支的一致性。在汇总时必须区分这些分区。
- 追加试验使用完全独立的登记清单和另一个作业。条件和对照见 PILOT54_ZH.md，不在主确认上挑选或追加候选。

## 操作顺序

工作目录为 distill34。工作站须能读取本项目固定的历史源目录与 Python 环境。缓存目录中准备 cloud52/templates 下两份既有云端脚本的原始字节。脚本仅用作构建输入，不能直接提交模板。预先准备原配对的 Linux 驱动、官方源码、编译器、模型仓和原来的 rootless_exec_v2.sh 环境。无密码、私钥或云端登录凭据随研究代码打包。

```text
python cloud52/pack52.py bridge <cache> <fast_aero_source_dir>
python cloud52/unpack52.py <cache> <package_key> <sha256_of_delivery>
python cloud52/bridge52.py
python confirm36.py joint816 physical hold460 timing
python confirm36.py joint816 physical hold460 timing --freeze
python cloud52/pack52.py audit <cache> <fast_aero_source_dir>
python cloud52/unpack52.py <cache> <package_key> <sha256_of_delivery>
```

对每个构建包，先检查传输摘要，将 tar 解至新的运算目录，核对 bundle.sha256 和全部源文件。登录节点仅检查源码和编译内核，不做飞行。运行前读出真实生成的包名、摘要与作业号。只有检查通过的目录才提交。包名由内容标识，重复确认不能重新选模。

```bash
sha256sum --quiet -c bundle.sha256
bash ../rootless_exec_v2.sh bash "$PWD/inside.sh" check morph 48
sbatch --parsable run52.sbatch "$(sha256sum bundle.sha256 | cut -c1-64)" > submitted52
```

确认 Slurm 已正常退出、退出码为 0、存在 result/complete.json 后，将以下成员在同一目录打成未压缩 tar。压缩轨迹已经按 xz 独立存储。通过 SFTP 下载该 tar 为缓存目录中的包名加 _delivered.tar，先对比云端与本机摘要，再执行导入。原始明细与统计程序保持分离。

```bash
j=$(cat submitted52)
tar -cf delivered.tar -- distill34/runs raw result/complete.json "result/machine_$j.json" "result/work_$j.jsonl" result/linux.json kernels/build.json kernels/paired_aero.so "slurm-$j.out" "slurm-$j.err" "started-$j" submitted52 bundle.sha256 spec52.json
sha256sum delivered.tar
```

主确认导入后按原流程调用 evaluate34.report('confirm', group)，按 VERIFICATION_ZH.md 分组复核，不能再启动 population.py 在本机复飞同名组。追加试验另用 panel54.py、cloud52/pack52.py pilot 与 cloud52/verify54.py，直接校验并读取归档内原始轨迹，不写入主确认目录。启动门槛不满足时不提交追加作业。
