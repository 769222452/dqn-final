# 本次研究的离线复核

只需看结果时先读 [结果报告](RESULT_ZH.md)，再按需要打开以下证据。所有命中率在各自清单上计算，跨清单不可相加。

| 复核问题 | 入口 |
|---|---|
| 目标函数、停止和成功标准怎样固定 | [登记](protocol.md)、[补充指标](ENDPOINTS_ZH.md)、[候选筛选顺序](SELECTION_ZH.md) |
| 哪一套学生进入主确认 | [冻结对象](freeze/confirm.json)、[模型内容审计](reports/weights60/audit.json) |
| 能否单独复算 1,088 组配对 | [逐任务计数](reports/eval_confirm_confirm/outcomes44.csv)、[原始飞行交叉核对](reports/crosscheck71/confirm/receipt.json) |
| 为什么有总体提升仍未采纳 | [任务清单](reports/casebook59_confirm/cases.csv)、[安全复核](reports/safety63/confirm/exceptions.csv) |
| 旧独赢任务是否还在 | [逐条重飞记录](reports/win_sets39_full/reconciled.csv)、[29 个遗漏](reports/shortage68/historical_gaps.csv) |
| 早期与后期干预的差异 | [选项覆盖](reports/opportunity72/summary.csv)、[早期配对](reports/precheck74/summary.csv) |
| 怎样检查打分增益 | [开发消融计划](ABLATION50_ZH.md)、[独立对照登记](ATTRIBUTION56_ZH.md) |
| 云端花了多少计算 | [作业表](reports/account62/jobs.csv)、[按角色的单任务耗时](reports/account62/roles.csv) |

## 文件布局

所有相对路径以 `experiments/v4r/selector_p/distill34` 为基准。研究源码及派生表在本地 Git 分支 `research-p34-autonomous-20261229`。原始轨迹与云端返回文件保存在 `E:/P34_research_20261229`。若移动存储，修改环境变量 `P34_DATA` 指向相同目录结构。

- `runs/<实验名>/plan.json` 保存逐例清单，包括各任务种子、航程和末速目标、目标格及模型身份。清单中沿用的 `fit` 指底层随机流。实际分区须读研究分组及独立清单，不能只按这个字符串分组。
- `runs/<实验名>/seal.json` 绑定计划和记录摘要。`records.json` 将每个任务键绑定到 SHA-256 与文件长度。E 盘的 `index/<实验名>` 保存相同的三份文件和复制校验结果。
- 原始证据相对位置为 `<计划摘要前 20 字符>/<任务键>.xz`，文件内包含完整计划身份。不同任务键可保存单架飞行、整组配对或多条分支，压缩文件数与仿真架次口径不同。
- `cloud52` 下的三个 `*_delivered.tar` 分别用于跨平台检查、主批复核和另一次补充试验。新对照 56 在本机运行，不能计入云端核时。
- E 盘上的 Git 归档只包含本次 selector_p 目录。解压可查看报告、模型、代码、清单、统计与图，复核原始轨迹还需要 E 盘的原始目录。重跑飞行还依赖主项目源码、保留权重、原有物理库和锁定的运行环境。压缩包单独使用不构成可独立重训的发行版。

## 本机复算示例

使用当时的 Windows Python 环境，PowerShell 当前目录为本页所在目录。下面只做复核和测试，未包含提交云端作业、生成新任务或更换模型的指令。

```powershell
$env:P34_DATA = 'E:/P34_research_20261229'
$python = 'D:/v6-mission-morph-clean/.venv/Scripts/python.exe'
& $python -B -X utf8 -m unittest discover -s . -p 'test*.py'
& $python -B -X utf8 bundle73.py audit
& $python -B -X utf8 crosscheck71.py confirm
& $python -B -X utf8 crosscheck71.py attribution56
& $python -B -X utf8 phase70.py
& $python -B -X utf8 opportunity72.py
& $python -B -X utf8 precheck74.py
& $python -B -X utf8 inputs75.py
& $python -B -X utf8 early75.py
```

最后两条命令在训练集上重新拟合小型比较模型并按原折分组复算，不训练正式网络。`reports/verification_final75.txt` 记录了本目录代码的完整测试命令和对应提交。原始证据中有 57 批已封存记录、15,365 个压缩对象。补充试验 56 的 544 个对象各保留三套完整飞行轨迹。

打包时按 Git 提交列出的文件逐一核对本机内容，避免部分克隆额外抓取不相关的远端文件。归档内每个文件回读后再核对 Git 对象 ID 和 SHA-256，校验清单单独存放。

`bundle73.py audit` 对已封存的原始文件重新计算 SHA-256，核对 Git 目录和原始索引。主比较由 `crosscheck71.py` 从压缩证据中的最终状态、约束记录和任务目标复算。配对检验用二项分布的组合数精确计算，重采样顺序按目标格排序，保留格内任务的三方配对。独立实现与原统计程序有相同的研究设计和原始输入，不能算新的重复实验。已存在的输出若与复算字节不一致会报错。不同环境下应先保存核对差异，避免覆盖原件。

## 恢复和存储记录

开发消融中 `eval_ruletime_development` 曾因磁盘空间暂停。日志中包含 335 条记录，其中 63 条是恢复后读取了相同哈希的结果，最终只有 272 个任务，统计按唯一任务键计算。[恢复核对](reports/restart66.json)

D 盘空间紧张时，对本次研究的部分 JSON、JSONL、CSV，以及项目里已有相同内容副本的四份历史 CSV 启用了 NTFS 透明压缩。逐文件核对了压缩前后的 SHA-256。原路径和文件内容不变，未删减轨迹、失败、模型或历史实验。
