# V4Q-1 至 V4Q-3：分析入口

本分支保存冻结源码、240个任务结果和完整中间过程。科学提交：0e37654157dba0be1947ca7602281f1404ddfc46。

请先看 [中文结果与原因](evidence/v4q/20261202/results/report/INTERPRETATION_ZH.md)，再看 [运行汇总](evidence/v4q/20261202/results/RUN_SUMMARY.md)。

- 已处理240任务，228条飞满1200 s；另3条真实越限、9条认证拒绝，失败全部保留。
- 同认证链strong-PC：17/20成功，M层13/16，零真实越限与认证拒绝。
- 原规则及最佳旧固定计划均2/20；新分段CL联合PC为1/20。
- 新八种规则未扩大旧成功集合。本轮没有训练神经网络或强化学习。
- 场景全部来自训练/开发集，本轮结果不能代替新的独立测试。

## 推荐阅读顺序

1. [冻结协议](experiments/v4q_20261202/PROTOCOL.md) 与 [运行入口](experiments/v4q_20261202/README.md)。
2. [方法对照CSV](evidence/v4q/20261202/results/report/method_comparison.csv)、[逐任务CSV](evidence/v4q/20261202/results/report/all_flights.csv)、[配对差值和区间](evidence/v4q/20261202/results/report/all_classical_paired_comparisons.csv)。
3. [控制器停止原因](evidence/v4q/20261202/results/report/controller_diagnostics.csv)、[预测配对统计](evidence/v4q/20261202/results/report/paired_prediction_summary.csv)、[失败记录](evidence/v4q/20261202/results/report/failures.csv)。
4. [全部原始认证与控制日志](evidence/v4q/20261202/results/attempts/)、[240条结果对象](evidence/v4q/20261202/results/store/results/flights/)、[历史引用与原完整状态](evidence/v4q/20261202/historical_reference/)。
5. [便于下载分析的ZIP](evidence/v4q/20261202/v4q_for_analysis.zip)。此ZIP不重复收纳大体积逐积分认证日志，完整日志在上述attempts目录。

![成功率对照](evidence/v4q/20261202/results/report/key_method_success_rates.png)

## 代码与完整性

新增科学代码位于src/target_rl/joint_plan.py、joint_experiment.py、joint_report.py，原物理源码保持不变；69项相关测试通过。操作包装器、阶段日志、事后解释脚本均在evidence/v4q/20261202/operations/。

完整2.85GB本地ZIP按文件展开上传，源码位于分支根，不重复上传单个大ZIP。[上传文件清单](evidence/v4q/20261202/UPLOAD_CONTENTS.json)与[SHA256SUMS](evidence/v4q/20261202/UPLOAD_SHA256SUMS)记录每个证据文件的字节哈希。上传完成状态见[UPLOAD_STATUS.json](V4Q_UPLOAD_STATUS.json)。
