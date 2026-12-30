# V4R 完整项目与冻结控制策略

本分支合并了[成对仿真提速版](https://github.com/769222452/dqn-final/commit/a41fac17474971dea7fa6dabadb069818b90dfbe)与[控制研究版](https://github.com/769222452/dqn-final/commit/8dfd260615fd3c8415e808fe1b052ebc49d240ce)的完整提交历史。原有固定构型、变构训练、测绘和模型采纳入口保持原样。[新增入口](run_v4r_control.py)单独运行变构研究策略，显式选择模型，复用仓库中的仿真器、构型库、教师与冻结学生。

## 快速复核

完整检出本分支，包括 `data`、`configs`、`src` 和 `experiments`。建议使用 Python 3.11 和[锁定的依赖](requirements-v4r-lock.txt)。第一条校验命令只用标准库。实际复飞需要 GCC、可写的 `.cache` 及 `runs/cache`。GCC 不在 PATH 中时可将 `CERTIFIED_FLIGHT_CC` 指向编译器。不同工具链请使用独立检出目录。

```bash
python -B run_v4r_control.py verify
python -B -m unittest discover -s tests -p test_v4r_control_sync.py
python -B run_v4r_control.py smoke --arm P
python -B run_v4r_control.py replay --arm J --seed 764830202
python -B run_v4r_control.py replay --arm L --seed 764830202
```

`verify` 核对[文件清单](experiments/v4r/selector_p/integration.json)、P 的构型选择规则、开局和学生权重、J 的 32 个源模块、冻结协议与两批开发数据。实际复飞还会执行底层完整性校验和编译内核检查。每次命令在一个进程中从零启动。沿用的 48 核配对配置标识只用于识别原协议。命令不会申请算力、训练网络、替换部署模型或打开独立测试集。

| 参数 | 具体机制 |
| --- | --- |
| `smoke --arm A` 或 `P` | 用存档中的同一学生对照原选形 A 和保留选形 P。对本机参考逐次核验决策、控制请求、执行、状态和终点。 |
| `replay --arm I` | 冻结学生 R03、开局蒸馏和 P 选形。 |
| `replay --arm T` | 使用相同 P 选形的全程教师。 |
| `replay --arm J` | 在 I 上增加基于真实反事实回报学习的自主决策。后续研究以 J 为基准，未替换生产策略。 |
| `replay --arm F`、`K`、`L` | 分别复飞中后段修正、叠加单向早期修正、叠加双向早期修正。仅供研究。 |

`replay` 只读取已公开的 544 例开发和 816 例补充开发清单，按唯一的扰动种子恢复原目标。代码中沿用原有的 `fit` 流标识。策略不接收任务编号或未来扰动。可另传 `--aero checked`，在原生内核中逐次比对参考计算。所有模式沿用 L2、1,200 s 任务、2,091 个构型、六档请求、8 s 过渡、双代理、后校正和独立审计。该研究配置已关闭真实 OCP 备用及 30 s 前视。命中容差为 ±5 km 和 ±25 m/s。

## 结果与适用范围

- [P 选形与原始对照](experiments/v4r/selector_p/README_ZH.md)详解第 48 秒起零档保持当前构型的条件。
- [自主回报学习主结果](experiments/v4r/selector_p/distill34/RESULT_ZH.md)报告 1,088 例确认任务。J 命中 897 例，T 命中 831 例，I 命中 812 例。J 有新增动压越限，仍保留为研究模型。
- [中后段及早期修正](experiments/v4r/selector_p/distill34/RESULT_P88_ZH.md)记录全部配对结论。两批开发合计 1,360 例，L 相比 J 救回 2 例、失守 2 例。未采纳 L。
- [提速说明](README_V4R_PAIRED_PERF_ZH.md)介绍完整气动库计算和证据复核机制。原有云端脚本及原始证据重新汇总仍需要对应作业的外部数据卷。本入口不依赖原机器的外部目录。

## 本次合并验证

[验证摘要及单例结果](experiments/v4r/selector_p/integration_checks.json)记录 Windows 本机验证。研究套件 332 项、P 选形 3 项、认证提交 26 项和集成入口 5 项通过，共 366 项。该数字只涵盖列出的测试套件。

P 的本机存档在 400 步执行中完全复现。另复飞 6 条完整轨迹，用于检查策略接入。可配对的 J、F、K、L 各 1 条与 Linux 存档的命中判定、约束事件和认证计数相符，浮点数存在微小差异。输出中的 `archive.sequence_exact` 比较完整序列摘要，`different_fields` 报告离散差异，`absolute_difference` 给出绝对误差。I 和 T 在所选开发任务没有同策略的原始对照行，故 `archive` 为 `null`。这些单例只检查实现对接，不计入论文性能样本。
