# 双冻结网络对照审计与开发检查

本目录复核 2026 年 12 月 15 日停止的作业 39550075。原实验使用提交 `eb80a4c2300c3b4a03027e4e57617ae98ae38067`。下述程序只在本机执行。没有云端提交、续跑、自动调参或正式测试入口。

## 复核顺序

在仓库根目录的 PowerShell 执行。Python 需要原 V4R 依赖。下列路径按本机归档结构举例，输出目录请使用一个新目录。

```powershell
$env:PYTHONPATH='src;.'
$env:TARGET_RL_CONFIG='configs/v4r_decision_restart_s23.yaml'
$env:CERTIFIED_FLIGHT_REQUIRE_COMPILED='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$P = 'D:/work/certified-v4r-api-20261202/.venv/Scripts/python.exe'
$A = 'D:/cloud_results/v4r_widepair_stopped_20261215'
$F = 'D:/work/v4r-fixed17-20261214'
$R = 'D:/cloud_results/v4r_fixed17_20261214'
$M = 'D:/cloud_results/v4r_dagger48_20261214'
$N = 'experiments.v4r.paired_review_20261215'
& $P -B -m "$N.progress" $A
& $P -B -m "$N.audit" $A "$A/recheck"
& $P -B -m "$N.coverage_audit" --work-root D:/work --results-root D:/cloud_results --out "$A/recheck_coverage.json"
& $P -B -m "$N.preview" --historical "$F/fixed/train.json" --archive "$A/recheck" --out "$A/recheck_design"
& $P -B -m "$N.controls" --dev "$F/fixed/dev.json" --fixed "$R/fixed_policy_v04.json" --morph D:/work/v4r-paper-20261214/s17_v05.json --reference "$M/seed_41/policy_v07.json" --fixed_rows "$R/development_v04/flights.jsonl" --morph_rows "$F/old_morph_s17_g05_dev.jsonl" --reference_rows D:/cloud_results/v4r_network_pair_20261215/morph_s41_g07_dev.jsonl --out "$A/recheck_controls"
```

- `progress.py` 校验具体实验的清单与进度，区分任务未返回、单侧返回和双边返回。对同一作业内重复、恢复后内容冲突、错误终止和截断行显式报错。进度不能充当完工证明。
- `audit.py` 仅接受特定停机身份和日志 SHA-256。核验每个压缩文件与内部载荷散列，校对实验、扰动、目标、模型、结果、回报和逐步证据。输出 5000 行清单、独立的仅固定命中明细、已核验飞行 JSONL 和分组报告。未观测项为空。停止时的结果始终标为 CANCELLED_PARTIAL。
- `trace.py` 对应旧的 13 列格式。检查 48 秒计划、12 秒请求、3 秒尝试、连续 8 秒过渡状态。未提交的拒绝尝试耗时为零。旧格式没有记录获准的动作编号，不能把升力请求当作实际升力。
- `coverage_audit.py` 按原收缩区域和边距重新计算 F/M，独立核对相同训练种子 17 的开发集比较及原选中的种子 41。按完整扰动场景对 F/M 成对重采样。开发集参与了选模，区间只作描述。名为 `test_...` 的旧目标是历史生成器的命名习惯，重建使用 84000–84399 的训练场景，按原训练清单哈希验收。
- `controls.py` 只接受已绑定的开发集和三个冻结检查点。固定模型硬锁 F8D_01351。变构模型的 free、zero_request、locked 三组都在起飞前设定，后两组将计划后三维投影为零并将投影结果带入下一周期。zero_request 仍准许选形，locked 将起始构型物理锁定并使用固定模式的观测、预测和动作空间。两组差异包含预测与权限变化，不能单独归因于阻力。不会从同一目标的多个结局中挑选最好值。
- 控制检查按顺序回放三套已归档学生策略，再检查种子 17 变构网络的两种干预。每个控制记录包含网络边界处理后的计划、保留计划、限幅副本、离散请求编码和解码、获准动作编号与对应升力系数档位、通道、源与目标构型及提交后状态。获准档位不等于真实气动力测量值。拒绝时获准动作、通道留空。完整记录在五个 JSON.GZ 中。

## 备选抽样，不替换原协议

`src/target_rl/v4r/paired_design.py` 提供 `paired-cells-v1`。几何范围取历史固定和变构样本凸包并集与任务矩形的交集。F 表示历史固定凸包内，M 表示历史变构凸包内且在历史固定凸包外。凸包仅用于设计抽样，不保证可达。该方案改变目标分布，不能与原命中率直接混合。

每组 400 个新扰动场景，同场景各配一个 F 和一个 M 目标。每个分层在 20 km × 20 m/s 网格内轮流无放回抽样，不使用飞行结局，保留难例。检查单一容差框覆盖、重复坐标、场景重叠及清单身份。该抽样不按面积等概率，需按分层报告。抽样参数属于开发建议，未作为新的正式科学协议。

`scripts/v4r_learned_drag.py` 的 collect 和 evaluate 增加显式可选项 `--paired-cells`。不加该选项沿用旧抽样。仅在使用新选项时，collect 需同时用 `--label-diagnostics`，按下表选择整段训练场景。train-policy 校验实际样本清单，需要同一拟合种子、`--allow-repeat-scenarios` 和 `--respect-label-status`。evaluate 的该选项仅接受独立开发段。旧的 48 核批处理、固定模型的历史拟合脚本及预注册文件没有改写。新清单尚未用于双臂重训，后续须让两臂读同一清单、使用相同分折及相同选模预算。

| 用途 | 训练种子 | 场景编号 |
|---|---|---|
| 训练 | 17 | 130000–130399 |
| 训练 | 23 | 131000–131399 |
| 训练 | 41 | 132000–132399 |
| 训练 | 59 | 133000–133399 |
| 训练 | 83 | 134000–134399 |
| 开发 | 共用 | 140000–140399 |

正式测试不在本次设计内。已经查看的停机样本只能用于诊断。若后续比较改进效果，应先冻结方法、独立目标、扰动和统计规则，再做等预算的配对验证。
