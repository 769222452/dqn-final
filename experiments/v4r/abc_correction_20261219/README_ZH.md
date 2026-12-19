# V4R 变构学生策略的修正网络与动态调度

这套驱动与历史计算分开存放。基础程序固定在 `dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd`，启动时设置 `LABEL_SRC` 指向该提交的干净工作树。驱动本身可以来自独立的修复分支。请在本目录运行命令，将每次实验写入单独的新目录。不要把脚本所在的新分支当成冻结求解器使用。

## 修改内容

- `app/dynamic.py` 和 `app/runner.py` 把同代已满足依赖的开发集、父策略采纳集和候选策略采纳集放入同一工作队列。一个进程返回后即可领取下一例。每个任务仍有独立批次、策略和场景身份。原始 360 例交叉实验入口也采用同一调度方式。
- 标签生成仍先于本代拟合，下一代只能在采纳决策之后采集。采纳函数只接收独立采纳集的配对结果。开发集保留原有监测、停止及历史最佳模型记录用途。
- `app/correction.py` 将每个合格的非初始标签与上一条实际保留计划比较。以裁剪后的可执行目标为准，最大绝对变化超过 1e-12 才计为改变。固定组只检验三个可用输出，禁止给出变构请求。未通过原标签资格判定的记录只进入审计。
- `app/dual.py` 为可选的双网络修正方式。保留原初始计划、归一化参数和普通修正网络，另拟合一套同结构的修正网络。辅助网络把改变计划的合格样本在抽样索引中放两次，保持计划的样本放一次。独立样本数、验证分母和梯度步数上限不变。两个修正量各占一半，使用同一实际状态与保留计划，合成后只执行一次原始计划限幅。
- `app/fitting.py` 保留普通模型、辅助模型、分组误差和内部筛选记录。若内部留出集的改变组误差未下降、总体误差上升或某组缺失，继续使用本代普通模型。通过内部检查的模型仍需接受原完整任务评价。首代仍是研究起点，不等于通过部署审批。后续采纳规则沿用冻结项目。
- `app/repair.py` 封装另一项对照，使用 ABC v1 初始计划与历史 v1 修正网络。每个网络使用自己的原始归一化参数。这个对照在开发案例中出现高度越限，仅用于复查，不能作为正式策略。

两种修正都是监督学习研究。新代码未更改 L2 扰动、1200 秒任务、2091 构型、8 秒过渡、48 秒计划周期、12 秒请求、3 秒认证、真实 OCP 接管以及原配置中的前视设置。航程和末速容差仍为 5 km 和 25 m/s。实验没有使用最终测试集。

## 执行与验证

环境沿用固定源的 Python 3.11、依赖锁文件及可用的编译器。Windows 在 PowerShell 中设置 `$env:LABEL_SRC` 并启用原虚拟环境。各脚本会使用冻结源并禁止生成 Python 字节码。

```text
python -B -m pytest -p no:cacheprovider -q checks
python -B checks/check.py
python -B checks/verify.py
python -B launch.py check --workers 4 --correction-mode dual
```

以下命令从归档的 ABC 变构 R0 复核 800 次已完成的教师飞行，按原分组使用 600 例拟合和 200 例内部验证。无需重新生成教师飞行。`work` 指与驱动目录并列的独立输出目录，历史原始记录应位于 `../work/r0/round_00`。可直接使用交付包内的 `train_rows.json` 及其固定摘要，从第二条开始。

```text
python -B archive_r0.py ../work/r0/round_00 ../work/train_rows.json
python -B fit_r0.py ../work/train_rows.json ../work/loss
python -B make_dual.py ../work/train_rows.json ../work/loss
python -B run_repair.py --out ../work/evaluation --workers 4
python -B run_dual.py --policy ../work/loss/policy_dual.json --out ../work/dual_eval --workers 4
python -B compare_repairs.py --work ../work --out ../work/comparison
```

最后一步要求 `../work/ref` 内有原作业 39671077 的完整对照证据。两次评估各跑相同的 80 个开发案例，按面板分别对完整扰动场景进行配对重采样。先前挑出的 14 例和其余 66 例分开列出。发生拒绝或越限的案例仍计入命中分母，仅正常飞完的轨迹用于完成时误差均值。旧数据来自 Linux，本轮验证来自 Windows。即使配置和模型摘要一致，墙钟限时及数值库差异也可能导致轨迹不同。

已有身份的任务只能用原代码、原配置和原目录续跑。部署驱动升级后应使用新目录。程序逐例核验绑定与内容，禁止将其他策略的成功记录挪入新结果。中途停止可以在输出根目录设置 `STOP`。发生未处理的工作进程错误将停止派发，保留错误记录。

## 后续训练

`launch.py train` 的默认模式为 `uniform`，执行原始拟合并记录分组误差。显式指定 `--correction-mode dual` 才会训练双修正网络。这项改动影响训练方法，需独立报告。两个实验不能混用缓存。两种模式均支持 `--variant anchored` 和 `--variant fresh`，保留原有场景分割、种子 17、预算与停止规则。本次没有启动多代正式训练。

双网络文件采用独立的 `v4r-abc-dual-correction/1` 格式，用 `app.dual.verify` 核验，并由 `app.dual.DualStudent` 在原执行链中使用。原始单网络加载器会拒绝该格式，避免静默漏掉辅助网络。独立脚本 `run_repair.py` 与 `run_dual.py` 只执行诊断，无自动采纳或发布操作。
