# project-latest 最大航程实验：证据审查与已有结果分析

本目录基于 **`project-latest / 1a3ace45946f0a0b25e680cc051ba9382d30c669`**，
不是 `certified-v4r-cloudfix-20261203`。基础代码、配置、代理、历史结果均保持原样。
新分支：`conference-evidence-project-latest-20261203`。

本次没有启动飞行、训练、寻优、性能负载或新云作业；当前 V4R 不属于此次证据分析。
这不是新 300 s 训练版本，也没有产生新的独立 300 s 科学结果。

## 可以核实的历史结果

| 方法 | 原报告 21 初态平均航程/km |
|---|---:|
| 原 V16 + 常值 CL | 2455.380336 |
| 原 V16 + RL seed101 | 2465.108355 |
| 改进执行层 + 常值 CL | 2511.933072 |
| 改进执行层 + 重新训练 PI seed17 | 2514.036098 |

以上原报告值已读取核对。重训练 PI/blocks 各有 21 份逐例摘要，均值已独立复算；
其余 10 组没有完整逐例集合，报告保留原汇总，不能声称全部配对区间已复算。
**执行层增益 +56.552737 km；改进层上的 PI 增益 +2.103026 km。** 两者分开归因。
21 初态包含 1 个名义点与 20 个扰动点；重训练每算法仅 1 个训练 seed。

## 本次实际输出

- 298 构型、ID/轴 `[298,18,20]`、318 个快照文件身份校验，五份代理的四项绑定哈希；
  298 份原始几何 MAT 确实存在，但本次未证明它们全部具有相同前缘。
- 54 份逐案例摘要，12 份含精确 300 s 观察；42 份重训练摘要没有轨迹，缺失保持为空。
- 全部七种子历史航程复算，含 seed59 的不利结果；与 improve 单种子实验分别报告。
- 训练阶段历史墙钟和本机资源观测，不承诺任何 96 核吞吐或新实验完成时间。
- 缺失、重复、身份差异、固定外形误标、终止矛盾、损坏记录和非有限数的纯数据测试。

主报告：[reports/REPORT_ZH.md](reports/REPORT_ZH.md)。
资产核查：[reports/SOURCE_AUDIT_ZH.md](reports/SOURCE_AUDIT_ZH.md)。
阻断清单：[COMPATIBILITY_BLOCKERS_ZH.md](COMPATIBILITY_BLOCKERS_ZH.md)。
协议草稿：[PROTOCOL_DRAFT_ZH.md](PROTOCOL_DRAFT_ZH.md)。
逐例完整字段：[reports/RESULTS_LONG.json](reports/RESULTS_LONG.json)；表格视图：[reports/RESULTS_LONG.csv](reports/RESULTS_LONG.csv)。

## 已验证命令

依赖仅 NumPy、PyYAML；测试需要 pytest。工具不会导入生产飞行或学习模块。
在仓库根目录、已有这些依赖的 Python 环境中执行。Windows 建议 `PYTHONUTF8=1`。
以下 `--out` 指向本新增目录；工具拒绝覆盖不同内容的文件，重复运行资源观测时选新目录。

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$PY = 'E:/work/target-rl-plan-20261201/.venv/Scripts/python.exe'
& $PY -B experiments/conference_evidence_300s/audit_sources.py --out experiments/conference_evidence_300s/rebuilt
& $PY -B experiments/conference_evidence_300s/analyze_existing_results.py --window 300 --out experiments/conference_evidence_300s/rebuilt
& $PY -B experiments/conference_evidence_300s/report_resources.py --out experiments/conference_evidence_300s/rebuilt
& $PY -B experiments/conference_evidence_300s/verify_outputs.py --out experiments/conference_evidence_300s/rebuilt
& $PY -B -m pytest -c experiments/conference_evidence_300s/tests/pytest.ini --confcutdir experiments/conference_evidence_300s/tests experiments/conference_evidence_300s/tests -q
```

`$PY` 是本机验证使用的现有环境，其他机器替换为其 Python 路径即可。无需运行原项目全部测试。
输出 JSON 的排序、固定种子统计可重复；资源时间/可用内存及当前 git 身份自然随运行改变。

## 代码结构与证据边界

`audit_sources.py`：读取配置、NPZ、manifest、代理元数据和源码，不构建环境。
`analyze_existing_results.py`：只读原始摘要及压缩步日志，输出完整逐例记录与缺失原因。
`common.py`：严格 JSON 读取、时间语义、分母、分层身份、交叉重采样统计。
`report_resources.py`：本机 affinity、可见 cgroup/调度声明与历史计时，禁止据此推导云端吞吐。
`verify_outputs.py`：重新校验原始文件哈希、输出计数和本目录 schema 约束，确认原源码未变。
`schemas/`：协议与逐案例格式。schema 结构校验之外还必须核查时间、证据文件和可比性。

`EXPECTED_CASES.json` 明确为 DRAFT、正式案例列表为空。54 是探索性库存数量，不是正式四组实验分母。
未满足身份和完整性要求时，主要比较输出 BLOCKED。内部统计函数的合成数据测试不是新科学结果。
没有任何程序将常值 CL 自动分配到固定外形组；现有常值 CL 日志均有换形证据。

完整性 VERIFIED 只表示指定证据检查通过；不表示全部科学结论通过。
原记录成功、实际约束复核和可复现策略三者分别报告。读取 300 s 前缀也不改变 1200 s 标签定义。
