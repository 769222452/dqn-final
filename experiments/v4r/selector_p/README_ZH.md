# 变构选形方案 P

本目录为独立的变构研究入口，沿用种子 17 的冻结学生、原有开局干预条件和后续修正。新入口默认使用 **P**，对照 **A** 需显式选择。固定构型、原训练入口和历史测绘记录保持原样。

## 决策规则

两组共用六档请求、等升力搜索、认证执行链与 8 s 过渡锁定。前 48 s 使用原选形规则。从 48 s 起，P 仅在零档、未锁定且当前构型仍满足等升力条件时，比较当前构型和最优候选的正则化评分。若差值不超过可行构型阻力系数极差的 1%（数值下限 1e−12），优先保留当前构型。非零档沿用原规则。详见 [入口](retained.py)、[选择器](selector32.py)、[评分](zero31.py) 和 [冻结配置](retained.json)。

## 本地复核

在本目录使用原工作区的虚拟环境。默认命令只核验配置和模型文件，最后两条命令各复跑一个历史任务。

```powershell
python -B retained.py
python -B test_retained.py
python -B retained.py --smoke
python -B retained.py --smoke --arm A
```

调用 `retained.run(x)` 使用 P，`retained.run(x, arm="A")` 使用 A。输入为原 V4R 的 L2 拟合任务行，含 seed、task、split=fit、target_range_km、target_speed_mps。每个进程逐条运行，勿在同一进程内并发切换选择器。返回结果包含任务绑定、模型身份、入口摘要和完整记录。

真实仿真依赖本工作区的 `curriculum_ops/paired_open_maps_20261226/matched48/teach29` 和已校验的 V4R 物理环境。单独检出本目录可核验配置，复跑还需要上述依赖。`retain.py` 仅供从原始回执重新核对归档使用。

## 证据与范围

[120 个配对开发任务](evidence/summary32.csv)中，A 命中 91 例，P 命中 95 例，新增命中 4 例，丢失 0 例。变构总次数由 2,762 降至 1,478。两组均无物理越限或认证拒绝。这是选择研究配置的开发证据，未验证全任务域的泛化提升。另有 4 个调试任务，单独统计。

[配对明细](evidence/paired32.csv) · [原试验协议](evidence/protocol32.md) · [本机复跑](evidence/retention_checks.json)

原始试验目录位于 `V4R_balanced_dagger_20261219/curriculum_ops/paired_open_maps_20261226/matched48/selector32`。原协议中的试验文件路径以该目录为准。完整证据包 `selector32_evidence.zip` 的 SHA-256 见 `retained.json` 的 `source_zip_sha256`。
