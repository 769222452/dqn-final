# V4Q-1—V4Q-3 开发实验入口

必须先读本目录 `PROTOCOL.md`。只运行预测核查、物理计划诊断和经典控制，不调用 `train`、`offline_plan` 的学习阶段或旧测试集。

环境：Python 3.11，原 requirements-plan.txt；继承原运行的虚拟环境即可。设置 `PYTHONPATH=src`、`TARGET_RL_CONFIG=configs/plan_feasibility_20261201.yaml`，四个 BLAS/OpenMP 线程变量均为 1。不要改配置。

按序执行，逐步检查输出：

```text
python -m pytest -q tests/test_joint_plan.py tests/test_plan_evidence.py tests/test_plan_identity.py tests/test_plan_experiment.py tests/test_plan_learning.py tests/test_plan_report.py tests/test_v4e.py tests/test_v4e_plan.py
python -m target_rl.joint_experiment audit
python -m target_rl.joint_experiment smoke
# 完成工程修复后，提交新增代码/协议；确认旧144个源码文件及物理资产SHA不变
python -m target_rl.joint_experiment plans --workers 5
# 阅读160条规则飞行结果，保持已冻结的方法与参数，不按结果调整
python -m target_rl.joint_experiment pc --workers 5
python -m target_rl.joint_experiment report
```

默认基准证据：`E:/work/target-rl-plan-20261201/runs/v4p_plan_20261201/F8D2000B/plan`。
默认新输出：本仓库 `runs/v4q_20261202/F8D2000B/`。可用 `--old`、`--out` 指定路径，不能混入其他身份结果。

每个阶段操作系统文件锁阻止重复批次。相同命令会验证身份、结果和日志SHA后跳过已完成任务；未完成整条飞行重新执行并保留旧attempt。出现工程异常停止新增调度，已在运行的任务结束后记录现场；科学认证失败正常保存、不得删去。

本轮使用完整原始起点快照，不从简化的高度/速度向量重新构造认证状态。所有正式方法共用20个训练场景。原16计划及旧起点规则只复用同身份的原始结果。

主要交付：`report/V4Q_REPORT_ZH.md`、`report/verdict.json`、`report/all_flights.csv`、`report/method_comparison.csv`、`report/paired_comparisons.csv`、`report/prediction_calibration_48s.csv`、图、全部 `store/results/flights/` 与 `attempts/`、`identity.json`、`SHA256SUMS`。
