# 变构RL优先，关闭30秒前视

本次明确关闭30秒前视；固定构型RL暂停。其余认证、独立审计、真实OCP、2091库和任务不变。协议见 `experiments/v4r/PROTOCOL_MORPH_NOLA.md`。

```bash
PY=.venv/bin/python WORKERS=48 CPU_BUDGET=48 bash scripts/run_v4r_morph_nola.sh
```

新配置 `configs/v4r_morph_no_lookahead.yaml`，输出 `runs/v4r_morph_nola_20261203`；不用旧输出。只有变构3轮上限、种子17，冻结后五方法各128测试案例。24小时总限、18小时训练软截止。工程准备、测速、训练、评价、报告逐阶段检查；报错或完成退出释放本Slurm分配，训练工程错误不自动重试。

`identity.json`绑定源码、唯一前视开关变化、资产、配置、分割、方法与协议。`engineering`证据记录前视关闭、候选2091、真实OCP受控接管及两条完整飞行；`day_forecast.json`使用本次目标机实测，不能沿用旧吞吐。`V4R_DAY_REPORT_ZH.md`/JSON汇报全部失败、采纳和五方法配对结果。

气动核查：快速预测的离散等升力缓存与认证链连续PCHIP求逆定义不同，不能直接混用；现有精确缓存与切片优化继续使用。暂不开展前视必要性消融，不宣称关闭前视后安全性或结果与原实验等价。
