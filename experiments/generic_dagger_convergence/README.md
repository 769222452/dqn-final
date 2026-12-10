# 单区域温控 DAgger 收敛实验

本目录是与飞行器实验完全独立的通用基准。只依赖 Python、NumPy 和 Matplotlib；程序不导入 `target_rl`、`certified_flight` 或任何飞行任务模块。单区域模型按小时更新室内温度，控制量 `u∈[-1,1]` 表示供热或制冷功率占额定功率的比例。教师是可由当前观测解析求解的一步温度/能耗/控制变化折中控制器；基线是比例恒温器。此基准用于检验数据聚合、选模和经验稳定监测的软件流程，不替代原高超声速任务结论。

`protocol.json` 固定场景范围、数据划分、训练预算和经验稳定初始规则。四个连续参数各分上下两层，形成 16 个等量分层；其余参数在全范围均匀抽样。每个训练种子的 1600 个场景中，1280 个场景的历代标签用于拟合，320 个场景只作内部验证；开发 400 个、测试 800 个场景使用不同随机种子和不相交的场景 ID。所有采集状态、教师动作、模型、评估记录和身份哈希在独立输出目录保存。

每代先让教师（R0）或上一代学生（R1 起）在同一训练场景中访问状态，再由教师标注这些状态。训练使用本代及全部历史的可用标签。每代在同一开发集上评价、记录损失与固定开发探针上的策略差异。最近五代的窗口判据需连续满足三次，且至少完成八代，才报告 `EMPIRICALLY_STABLE`；这不是数学收敛或全局最优证明。即使后代退化，也保留所有版本，按开发集平均成本选择历史最优。五个种子的所有版本选定后，在单次最终测试阶段评价各个种子的冻结最佳模型及恒温器；全局最终模型按开发集选择，不依据测试结果更换。

运行：

```bash
python -m pytest -q experiments/generic_dagger_convergence/test_convergence.py
python experiments/generic_dagger_convergence/run.py --out runs/generic_dagger_smoke --smoke
python experiments/generic_dagger_convergence/run.py --out runs/generic_dagger_convergence_20261210
```

`--smoke` 使用另一个明确标记的小规模配置，只验证流程，不与正式结果混用。首次运行须使用空输出目录；中断后允许在身份一致的同一目录续跑。失败和中断记录保留，不覆盖旧实验。正式程序先冻结 `identity.json` 及全部场景，再逐代产生 `generation_history.csv`、`convergence_report.json`、`model_selection.json`、`final_test_report.json`、图表及 `experiment_report_ZH.md`。输出目录位于 Git 忽略的 `runs/`，不会覆盖任何历史实验。
