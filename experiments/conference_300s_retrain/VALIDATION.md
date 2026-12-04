# 300 s 任务改版验证

本地 Windows / Python 3.11 的相关回归测试：**127 passed in 50.97 s**。

```text
python -B -m pytest -q --import-mode=importlib \
  experiments/conference_300s_retrain/tests experiments/conference_retrain/tests \
  tests/test_learning.py tests/test_certified_flight.py \
  tests/test_aoa_objective.py tests/test_aoa_surrogate.py
```

验证覆盖：300 s 物理终点、旧 1200 s 配置不变、任务配置差异白名单、代理剩余时域、真实 OCP 时域裁剪、最后一步前视终点、25 个决策时刻覆盖、跨任务模型/检查点拒绝、失败保存、数据切分、冻结与缓存完整性。

初次运行暴露两处新增测试夹具仍使用旧时域，以及两处历史测试在 Windows 下遇到路径分隔符差异。已修正测试时域，并将两个逻辑报告路径统一输出为 POSIX 路径；这不改变控制器或 Linux 上的路径值。修复后重新运行完整集合，全部通过。

JUnit 原始输出见 `validation/local_junit.xml`。云端正式入口将重新运行同一集合，并保存每次阶段日志。正式训练前还必须完成新代理资格检查与固定/变构各一条真实认证链上的完整 300 s 飞行；本地测试通过不等于这些飞行已完成。
