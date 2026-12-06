# 300 s三项仿真实验

本目录把三种研究问题分开，实验定义冻结在`PROTOCOL.json`。不修改`src/`或`configs/`，不重训已有RL网络，不覆盖历史结果。

| 项目 | 完整方法的对照 | 数据范围 | 可以回答什么 |
|---|---|---|---|
| 常规轨迹优化消融 | 同一冻结RL策略＋物理等升力控制器 | 名义初态，7种子×2组新飞行 | 当前冻结策略对常规双阶段规划执行层的依赖 |
| 跨初态泛化 | 固定G42＋无规划航迹角反馈 | 40个既有未见初态，全部7种子 | 完整方法相对基础反馈的跨初态表现 |
| 变构贡献 | 固定G42＋同执行层＋分别训练的RL | 同40初态、同7种子配对 | 在相同训练预算下允许变构的收益 |
| RL补充对照 | 同允许变构、同执行层＋常值CL | 同40初态 | RL自身的航程增量与完成率差异 |

第一项只切换`physical.primary_controller`，由`surrogate`变成已有的`physics_baseline`。物理控制器使用当前Mach和等升力反求攻角，仍调用原选形与过渡模型。安全校正、前视与应急OCP继续存在，原代理仍可用于前视内部滚动预测；不得把这一组叫作整个系统完全没有轨迹优化。应急OCP与安全修改次数必须和结果同时报告。

第二项的基础反馈无离线参考轨迹，也不使用主动保护；此前用9个开发初态选择参数。报告保留已有规划＋NDI和TVLQR的独立证据，但不能将基础反馈视为最优经典方法。该比较体现整体方法，不单独归因于RL。40初态已经公开，属于追溯补充研究。

## 运行

工作目录为仓库根目录。使用已有Python环境，BLAS/OpenMP各1线程。运行前执行：

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -m pytest -q -o addopts= experiments/conference_modules/test_modules.py
python -u -m experiments.conference_modules.run run --workers 2
python -m experiments.conference_modules.verify
python -m experiments.conference_modules.report
python -m experiments.conference_modules.package
```

输入权重及资格报告已按原冻结清单复制至`evidence/conference/20261206_module_studies/inputs`。运行文件写入`runs/conference_modules_20261206`。已有完成回执必须通过输入、源码、运行环境、summary及steps的哈希检查才可复用；异常被记录而不是删除。若有工程异常，本轮停止并保留现场。

第一对可先用`--seed 17 --workers 2`运行，完成后全批命令会复用该对已完成结果。运行身份只绑定执行文件，后续添加报告和测试不会更改飞行定义。`RUN_IDENTITY.json`保存执行提交，结果提交不替换执行身份。

## 输出

`evidence/conference/20261206_module_studies/report/`内提供中文报告、PNG/PDF及全部逐种子逐初态CSV。01为常规规划消融，02为跨初态对比，03为变构贡献，04为同执行层RL增量。图中误差线是7种子范围；场景均值的95%区间按场景重采样，不把同场景的7种子重复当成独立场景。

未完成飞行保留原终止航程、时刻、原因和回报，其300 s航程留空。数据不能通过删失败案例、填入期望值或调整终点来改善对比。

`raw_flights.zip`保留新飞行的每步状态、控制、构型、认证证书、搜索、应急调用和完整身份。`RAW_MANIFEST.json`提供包内逐文件SHA256及ZIP自身SHA256；打包后逐文件回读校验，原`runs/`目录不删除。复核时可在独立目录解压，并按清单验证；重绘脚本期望这些文件处于`runs/conference_modules_20261206/`，可解压至该新建目录，禁止覆盖不同内容。

`verify.py`对全部新飞行的每个3 s执行段重新计算0.5 s实际积分及0.1 s独立审计，并按逐步状态重放原冻结RL动作。它不重新求解规划、不重新训练。
