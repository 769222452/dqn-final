# 历史1200 s最大航程：前300 s阶段与模块证据

分支：`conference-300s-2091-evidence`。历史基础 `1a3ace45946f0a0b25e680cc051ba9382d30c669`，
继承 `conference-evidence-project-latest-20261203` 的已发表证据树（远程提交 `8f64ab8a8ed7d41944384bb0275f707c270b3a1f`）。
原有 `experiments/conference_evidence_300s/` 完整保留。本目录只增加数据处理工具和产物。

**入口：[中文证据报告](artifacts/EVIDENCE_REPORT_ZH.md)**；[兼容性矩阵](artifacts/ASSET_COMPATIBILITY.json)；
[未解决问题](artifacts/BLOCKERS.md)；[图表目录](artifacts/figures/FIGURE_INDEX.json)。
这是已有1200秒任务的阶段分析，没有生成新的300秒任务、飞行或学习结果。

## 运行

依赖：Python≥3.10、NumPy、SciPy、PyYAML、Matplotlib；测试另需pytest。已使用本机现有虚拟环境。
不会导入生产飞行/优化/训练模块。没有SSH连接、任务提交或终止接口。

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$PY='E:/work/target-rl-plan-20261201/.venv/Scripts/python.exe'
& $PY -B experiments/conference_evidence/build.py --reference-repo E:/work/v4r-24h-20261203 --out experiments/conference_evidence/rebuilt
& $PY -B -m pytest -c experiments/conference_evidence/tests/pytest.ini --confcutdir experiments/conference_evidence/tests experiments/conference_evidence/tests -q
& $PY -B experiments/conference_evidence/verify.py --out experiments/conference_evidence/rebuilt
```

`--reference-repo` 只读取指定提交 `2b8139d2b9cf0fa195fbb71805d4024ae887a8d9` 的Git对象，不读取该仓库可变工作树，
不checkout、不改配置、不拉取缺失对象。不提供时明确报告2091参考缺失。
若本地为partial clone，某些tracked对象未物化，分别记录“提交内路径存在”和“本地内容不可读”，不代换其他文件。
输出目录必须在本目录内且为空，不覆盖不同内容。未找到字段保留null，损坏案例保留错误及分母。
正式交付的 `artifacts/` 保留原样，复算请使用新输出目录。

单独资源观测：

```powershell
& $PY -B experiments/conference_evidence/resources.py --out experiments/conference_evidence/resource_check
# 可选 --job-state /path/to/existing_job_snapshot.json；只是读取带时间的JSON，不执行调度命令。
```

## 内容

| 工具/产物 | 作用 |
|---|---|
| evidence.py | 严格读取、时间边界、分阶段指标、固定构型验证、五组配对接口 |
| assets.py | 历史资产重新哈希、298前缘坐标检查、2091表合并与模型绑定审查 |
| figures.py | 全部有日志案例图，以及九类论文对照图；PNG/PDF/CSV |
| resources.py | 配额/affinity/内存/物理拓扑与历史墙钟，读取可选作业快照 |
| build.py / verify.py | 一次生成、独立完整性核验，不运行科学仿真 |
| artifacts/cases.json | 63份历史摘要、原字段、身份、阶段、缺失状态 |
| artifacts/phases.csv | 0–90、90–300、0–300、0–1200 s；后两项累计 |
| artifacts/trajectories/ | 每例状态、0.5 s气动/约束/攻角、3 s构型记录CSV |
| artifacts/generalization_cases.csv | 七训练seed与一份共享常值参考的全部41初态，共328条 |
| artifacts/HISTORICAL_FILE_HASHES.json | 基础版本源文件与数据SHA256 |

主对照图的三个案例按执行层角色指定：V16、攻角修正、aligned@minimal_first，均为名义常值CL轨迹。
它们不冒充重训练PI seed17或21初态平均。每份可用轨迹另有单例图，索引和CSV在 `CASE_INDEX.csv`。
图09是证据缺失表，不制造固定构型组柱状数值。完整图号、来源、口径见 `FIGURE_INDEX.json`。

模型哈希匹配只证明保存的文件对应，不能恢复历史dirty source或omitted权重。现有主PI的12秒干预/开环续接/1200秒标签定义保持不变。
全过程约束不能只凭采样峰值或SUCCESS复核；五组正式比较缺少身份完整的固定构型对照，保持BLOCKED。
本次历史资料已被查看，描述性统计不重新宣称事前注册、独立测试或全面鲁棒性。

## 后续实跑版本

在本次证据审查之后新增的实验见 [2091 构型实跑协议](RUN_PROTOCOL_ZH.md)。
`prepare_runtime.py` 校验并安装参考气动资产；`smoke_runtime.py` 做工程单步预检；
`run_experiment.py` 冻结五组完整飞行计划并保留每例逐步记录与认证证明。
这部分是新的 2091 库迁移实验，结果和上文历史 298 库的追溯性分析分开存放。
冻结的 `plans/pilot.json` 与 `plans/full.json` 分别列出 5 和 357 个完整 1200 s 飞行；
云端独立作业脚本见 `cloud_ops/`。先完成五组 pilot 并检查真实认证日志，再执行正式计划。
结果用 `cloud_results.py --plan <计划> --runs <运行根目录> --out <新分析目录>` 汇总，
保留所有失败、缺失和提前终止案例。A 组采用物理主控制器，但与 B–E 共用经过资格验证的
代理前视保护；B−A 只表示主控制路径的差异。
