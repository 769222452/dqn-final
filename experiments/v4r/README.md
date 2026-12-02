# V4R 实现与证据索引

- 科学冻结规则：[`PROTOCOL.md`](PROTOCOL.md)。
- Linux 单入口与恢复：[`CLOUD_README_ZH.md`](CLOUD_README_ZH.md)。
- 配置：`configs/v4r_full.yaml`、`configs/runtime_v4r_full.json`；历史 V4P/V4Q 入口保留。
- 代码映射：`actions.py` 宏动作；`observation.py` 观测白名单与单位；`rollout.py` 同快照反事实；`flights.py` 认证全飞行；`store.py` 原子证据；`learning.py` 差分五网络与分组验证；`scheduler.py` spawn 作业；`benchmark.py` 目标机吞吐；`runner.py` 自动阶段门；`report.py` 配对独立测试。
- 清单：`runner.doctor` 输出完整 resolved config、依赖/源、实测资源及 `split_manifest`，运行时冻结到 `runs/v4r_full/split_manifest.json`。
- 状态：`READY_FOR_CLOUD.json` 区分实现、开发机完整链、目标机负载、pilot 学习、最终评价。它不是实验结果。
- 本机机器可读验收：`LOCAL_TESTS.xml` 与 `LOCAL_ENGINEERING.json`；中文说明见 `LOCAL_VALIDATION_ZH.md`。

`LEGACY_RULE` 每 12 s 重算原 pfb；30 个变构参数选项或 5 个固定参数选项每 48 s 固定其参数，但底层仍以原 3 s 认证执行。观测 30 项的次序、名称和单位由 `src/target_rl/v4r/observation.py::NAMES_UNITS` 唯一给出。存储 schema 分别为 `v4r-parent/1`、`v4r-advantage-label/1`、`v4r-differential-ensemble/1`、`v4r-api-round/1`、`v4r-independent-test/1`。旧 30 维 CL 网络即使输入维数相近也不能加载为 V4R stage。
