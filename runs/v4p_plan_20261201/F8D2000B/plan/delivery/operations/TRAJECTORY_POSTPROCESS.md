# 计划级实验：代表性轨迹后处理

本工具位于运维目录，未修改冻结提交 `5f29824` 的源码、配置或科学实验。只解析已经保存的 `flight.jsonl.gz`，不运行飞行、OCP、预测器或额外动力学积分。

## 正式调用

仅在全部闭环评价任务完成后执行一次：

```powershell
E:\work\target-rl-plan-20261201\.venv\Scripts\python.exe E:\work\plan_operations_20261201\extract_trajectories.py
```

默认输出为 `E:\work\target-rl-plan-20261201\runs\v4p_plan_20261201\F8D2000B\plan\report\representative`。工具先校验完整部署批次、实验身份、每个结果的选择器依赖身份和内容哈希，再校验所选原始 gzip 的 SHA-256。输出目录非空时拒绝覆盖。

在看到正式结果前固定独立采纳场景 0，以及 `start_rule`、`fixed_G_s0`、`ridge_G_s0`、`mlp_G_s0`。完全等价策略按部署索引读取其 canonical 结果，保留原选择器名称和别名关系。这里不筛选表现最好的场景或拟合种子。

## 提取口径

- 首个 RK k1 点加每个 0.5 s 步末端，1200 s 完整飞行为 2401 个点；所有原始 RK 证据仍保留。
- 实际升力系数为 `lift_N / (actual_q_Pa * S_ref_m2)`，阻力系数同理。原始真值样本中包含密度倍数的 CL/CD 另列保留。
- 策略 CL 目标、认证后 CL 指令、实际 CL 分开列出，不能把三者差异都解释成跟踪误差。
- 源构型、目标构型、8 s 过渡进度和指令锁定分别保存。构型编号是类别，不做编号插值。
- 3 s 边界取前一执行区间的末端控制；新右侧命令另存于决策 CSV。
- 原始整段全部 RK 样本的约束最小裕度与认证事件保存于决策表。0.5 s 图不是安全审计替代品。
- 输出含轨迹、CL/变构/计划、动压/热流代理/过载三类中文 PNG/PDF、原始派生 CSV、结果、提取核验和输入/工具哈希清单。

## 已完成的解析验证

`--self-test` 已通过，验证 RK 下标、时间、系数归一化和过渡进度。

工程飞行输入：`runs/v4p_plan_20261201/F8D2000B/engineering_benchmark/case00_full1200/flight.jsonl.gz`。

预览输出：`E:\work\plan_operations_20261201\benchmark_trajectory_preview_v2`。

核验得到 2401 个点、400 次执行、17 次变构、无未提交执行；终点状态与原始 outcome 一致。预览图已目视检查，中文字体为 Microsoft YaHei。这个样例来自训练场景的工程检查，不是正式独立采纳场景结果；图例和清单已明确标记。

最终交付时将本工具和本说明一并保存，并把代表性轨迹目录加入最终交付哈希清单。代表性目录自身已有 `SHA256SUMS`，不用修改冻结的报告源码。
