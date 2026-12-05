# G42 共同初始构型：本地验证

日期：2026-12-05。Windows、Python 3.11，独立工作树 `conference-300s-g42-20261205`。

```text
python -B -m pytest -q --import-mode=importlib \
  experiments/conference_300s_g42/tests experiments/conference_retrain/tests \
  tests/test_learning.py tests/test_certified_flight.py \
  tests/test_aoa_objective.py tests/test_aoa_surrogate.py

138 passed in 43.61s
```

- 原 BrakeLadder 元数据证明 `ladder_00000` 的母构型为 G42，上下表面变形系数全部为零。
- 原来源表与运行表中 G42 的 CL、CD、有效掩码逐位相同；历史 G42 表的浮点差异及来源 SHA256 记录在 `g42_identity.json`。
- 允许集合、构型数量、气动原表、物理限制、CL 动作、训练预算及早停规则与父版本一致。
- 固定组的实际轨迹检查接受 G42，拒绝冒充 G42 的 01412 记录；运行配置拒绝 01412 实验的代理元数据。
- 整个 `src/`、`configs/`、`tests/`、`scripts/`、`data/` 及旧实验目录相对父提交未改。
- `bash -n` 检查云端启动脚本和 Slurm 脚本通过。

这些是代码与数据处理测试，不是新实验的完整飞行、训练或泛化结果。云端进入训练前仍须完成新代理资格及两组完整 300 s 认证飞行检查。
