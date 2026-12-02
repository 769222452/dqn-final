# V4Q-1—V4Q-3 交付入口

优先阅读 [结果与原因](report/INTERPRETATION_ZH.md)，然后查看 [运行汇总](RUN_SUMMARY.md)。

- 本轮完成 240 个任务，228 条飞满 1200 s；没有训练网络。
- 同认证链 strong-PC：17/20 成功，M 层 13/16，零真实越限、零认证拒绝。
- 新分段 CL 联合 PC：1/20 成功；八条新增规则未扩大原成功集合。
- 完整逐条数据：report/all_flights.csv（240 条新增 + 320 条引用旧计划）。
- 方法统计：report/method_comparison.csv；全部经典配对比较：report/all_classical_paired_comparisons.csv。
- 原始单任务结果：store/results/flights/；每条飞行全部认证/控制日志：attempts/。
- 预测检查：report/paired_prediction_summary.csv、fixed_plan_terminal_prediction_audit.json。
- 科学协议：源码 experiments/v4q_20261202/PROTOCOL.md；依赖与身份：identity.json。
- 文件校验：SHA256SUMS；原始日志/表格核对：report/DELIVERY_VERIFICATION.json。

数据均来自开发场景。事后可完成集合与部署方法命中率分开，失败未删除，未按结果更改参数。
