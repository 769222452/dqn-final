# 完整计划标签后处理

脚本：`E:\work\plan_operations_20261201\label_diagnostics.py`

只读输入：冻结实验 `5f29824`、身份 `ecaed686163f9f9883cb24e82c8d8de34ddd4a9b9e330df6fe83360ba71c0270` 的 `plan/identity.json`、`store/` 和最终 `plan_labels.jsonl`。不导入项目模块，不启动飞行、训练或改变选择器。

仅在全部标签完成后，由主任务调用：

```powershell
& "E:\work\target-rl-plan-20261201\.venv\Scripts\python.exe" -B "E:\work\plan_operations_20261201\label_diagnostics.py" --repo "E:\work\target-rl-plan-20261201"
```

固定输出：`runs/v4p_plan_20261201/F8D2000B/plan/report/label_diagnostics/`。

校验完整的32场景×4时刻×16计划、状态及快照SHA、每条结果SHA、共同特征、实验身份、原始记录与最终JSONL一致。不可达、部分、缺失、重复、非完成或非有限标签会使后处理拒绝，不写正式诊断输出。真实认证截断、模型域退出等具有有限回报的完整结果照常保留。

比较原规则、只改航程偏置、只改制动、全部16计划的逐状态事后最优。G相同时先原规则再最小计划编号；不改判据、不调选择器。按时刻输出均值/增益/命中增减/覆盖/失败类别，并输出联合空间相对于最佳单因子的额外空间。它不是因果贡献分解，不能把不同时间点相加或作为闭环策略收益。

输出：中文报告、summary.json、by_time.csv、factor_comparison.csv、state_comparisons.csv、all_labels.csv、failed_labels.csv、non_hit_labels.csv、实验身份全文、逐输入文件SHA、工具副本、PROVENANCE.json、SHA256SUMS。`failed_labels` 指执行失败；正常飞完未命中另外保留在 `non_hit_labels`，不会删掉。

已执行纯内存合成算术自检：2场景×4时刻×16计划，偏置/制动/联合增益分别0.25/1.125/2.0，命中增加2、联合额外均值0.75，失败与物理越限分类、完整覆盖、缺失/重复拒绝和基准平局优先均通过。未读取正式部分标签，未产生正式输出。

复核自检：

```powershell
& "E:\work\target-rl-plan-20261201\.venv\Scripts\python.exe" -B "E:\work\plan_operations_20261201\label_diagnostics.py" --self-test
```

已有输出会先验证输入/工具身份和每个输出SHA；一致则返回 `EXISTING_VERIFIED`，不覆盖；不同则拒绝并保留现场。
