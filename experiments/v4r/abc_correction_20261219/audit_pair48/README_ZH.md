# V4R 共享更新与动作执行诊断

本目录只读复核种子 17 的三轮试验。训练代码基线为 6e0550d236b949031a809fb030e02aee545d6c61，认证源为 8a226cd23fa53c60ba52d5da9e06aae24ee915c4。审计目录与生产程序隔离，不启动云作业，不打开最终测试集，不发布新策略。

## 复核步骤

在原来已配置好的实验环境中运行。工作目录为 experiments/v4r/abc_correction_20261219，LABEL_SRC 指向独立的认证源，PYTHONPATH 包括当前目录、认证源的 src 和认证源根目录。使用 Python 3.11，设置 ADAPTIVE17_PROFILE=center、ADAPTIVE17_OPEN=1、ADAPTIVE17_PILOT48=1，ADAPTIVE17_ROOT 指向独立工作目录。不要使用 Python 的优化模式。主命令只读取归档，输出目录必须是新目录。

```powershell
$env:PYTHONPATH = "$PWD;$env:LABEL_SRC/src;$env:LABEL_SRC"
$env:ADAPTIVE17_PROFILE = "center"
$env:ADAPTIVE17_OPEN = "1"
$env:ADAPTIVE17_PILOT48 = "1"
$env:ADAPTIVE17_ROOT = "$AUDIT/review_runtime"
python -B -m audit_pair48.review "$AUDIT" "$PRIOR/paired48_evidence.zip" "$AUDIT/review_new"
```

AUDIT 是含三份紧凑输入与 crossover 目录的审计根目录，PRIOR 是上次三轮试验归档目录。复核包内上次归档存放在 prior 子目录。使用原有虚拟环境 Python。三份 gzip 按解压后 JSON 字节验证 SHA-256，上次归档按 ZIP 整体校验。脚本只展开旧归档中需要的模型和台账。审计复核包不包含用于重新运行整个生产训练的数据库与依赖环境。

如需从原始云端数据重新生成紧凑证据，在密封源目录之外执行下列操作。ORIGINAL 是上一作业含 complete.json 的输出根目录。保留原始导出字段顺序和 Python 版本。归档脚本中首次变化时间是记录步起点，导出的 CSV 将状态变化时刻改为记录步末。

```powershell
python audit_pair48/archive.py "$ORIGINAL" "$AUDIT/audit_576.json.gz"
python audit_pair48/export_inputs.py "$ORIGINAL" "$AUDIT"
```

仅需重新做 8 次交叉复飞时，在隔离目录中运行以下独立入口。复核现有结果时无需执行。每个策略由两个源模型的初始计划头和后续修正头组合得到，不得作为正式训练产物接入课程。

```powershell
$env:ADAPTIVE17_ROOT = "$NEWROOT/crossover"
python -B -m audit_pair48.crossover "$PRIOR/paired48_evidence.zip"
```

## 指标约定

- diagnose 对同一采集状态重放当前 48 s 内的 4 次请求，依据首次分离时刻作判断。相同状态假设只在首次分离前成立。连续计划的投影以采集策略为原点，和网络权重的步长属于不同量。
- threshold 沿实际测过的六维替代计划方向插值，仅测请求首次变化。中间幅度无回报标签。
- heldout 在轮内按决策头留出整个场景，使用记录的原计划、剪裁后动作、在线观测和其他训练场景的真实回报差。它不使用采纳记录或测试数据来拟合。状态选择、动作菜单和决策时刻已由历史试验给定，不能作为新策略闭环成绩。
- risks 核对保留模型、采集策略和实际反事实基准，分开统计已会任务和新能力。用于排序的终点误差仅来自离线的训练任务。采纳集只用于回顾性分析。
- verify_cross 校验 16 条完整轨迹、四种组合的权重、8 对共同前缀，重算 24 组首次差异。执行时刻用步首，物理状态用步末。
- 用最新报告中的勘误解释旧报告。certified_index 指向认证升力表。source 和 target 是过渡端点，无法代表连续变构的完整表面几何。

所有结果均为诊断证据。不得跨采集策略直接拼接优势标签，不能据此认定任何新策略通过采纳。
