# P34 仿真研究的复查方法

本目录位于保留 P 的独立工作树 experiments/v4r/selector_p/distill34。正式模型、底层构型选择、认证程序和任务清单均沿用各自的身份，任何文件身份不相符时程序会拒绝复用。所有脚本从本目录执行。示例中的 python 对应原试验的 Python 3.11 环境。

## 数据和运行条件

依赖原配套运行目录 curriculum_ops/paired_open_maps_20261226/matched48、配套 V4R 物理源和本地加速后端、冻结的 R03、阻力残差模型、开局蒸馏文件及对应构型库。代码仓库本身不含全部这些外部资源。确认时先查看 runs/historical/plan.json 里的 binding 和 ../retained.json。不能换成其他控制版本来复用这里的物理证据。

每个研究组对应 runs/组名 下的 plan.json、progress.jsonl、records.json 和 seal.json。计划的规范化 SHA-256 为组身份，前 20 个字符是原始压缩证据的目录名。每个键对应一个 .xz 文件。环境变量 P34_DATA 指向这些目录的共同父级。完整性复查同时验证记录摘要与压缩文件摘要。源或环境不符、未封存、缺失的场景、重复的种子和不完整配对不会被作为完整结果统计。存储与恢复机制见 bench.py。用同一命令恢复中断任务时应保留整个 runs 目录和原始证据目录。progress.jsonl 可有重复尝试，终表用唯一键和封存记录，不按日志行数计数。

工作线程数默认 5。每进程禁用内部并行。原始空气动力学、L2 扰动、构型数、认证链和任务判据不变。真实备用 OCP 与 30 s 前视沿用当前 P 工作版本的关闭配置。不要用另一版打开保护的飞行记录补齐本次分母。

## 复查现有结果

```text
python account39.py manifest
python progress34.py historical pilot energy_historical rescue_fit fresh_fit
python -m unittest discover -s . -p "test*.py"
```

从已有封存证据重建训练分析时，可以跳过所有生成飞行的命令。对于已经使用过的输出名称，代码要求现有文件逐字节一致。另做探索时用未使用过的报告名。若要从零复现，先在新的工作树中另设输出与证据目录，以免复用原始计时等与墙钟相关的数据。原始计时和压缩文件摘要不要求跨次运行完全一致，执行路径、任务判定、配对关系另做一致性验证。外部依赖需按原工作区布局准备。

## 生成训练分区和辅助模型

下面的命令按依赖关系排列。population.py register 只生成清单，已封存的清单不需要再次生成。

```text
python anchor.py --smoke
python anchor.py
python population.py register
python restart_test.py
python late_check.py
python branch34.py
python probe35.py
python response35.py
python improve36.py historical
python coast37.py
python run35.py historical
python trace38.py repeat
python tiers39.py historical
```

首批 148 例采用固定的稀有问题案例。pilot 中只针对原航程不足案例运行的附加动作一律不进入选择器。各拟合组的 energy、early、ramp、memory 分别存储完整菜单或事前定义的观测条件能触发的动作。不同程序共享分支前的仿真状态，在内存中恢复之后仍逐步执行真实认证链。学习标签只来自实际改变计划的分支。无动作变化、无机会访问和实际优势恰好为零分别存储。

```text
python screen37.py historical_base historical --no-ramp
python tradeoffs39.py historical_base
python rule37.py rule_historical historical
python contrast39.py contrast_hist historical --no-ramp
python contrast39.py contrast_one historical --no-ramp --freeze evidence
python readlive37.py contrast_one historical
python chart39.py
```

对于任一后续拟合组 G，可将下列命令中的 G 替换成 rescue_fit 或 fresh_fit。历史组的 ramp 和 memory 在相应辅助模型准备完毕后单独生成。执行 trace38.py G 和 tiers39.py G 可分别复查请求记忆与内部档位比较。levelstudy39.py G 是可选的数值敏感性复飞，仅在有差异且另列执行记录时使用。没有完成它的组不能引用相应的命中差异。

```text
python population.py G
python run35.py G
python improve36.py G
python improve37.py G
python improve38.py G
```

## 哪个结果能回答哪个问题

- screen37.py 的 direct 和 delayed 使用相同候选和特征。前者比较原学生，后者在训练标签中考虑继续等待的真实后续回报。dual、retain、caution 对原任务丢失的惩罚不同。
- rule37.py 使用可观测的阈值来决定是否介入。它使用相同的辅助响应模型，没有训练终点回报选择器。可用它分离新控制方案和选择学习的贡献。
- contrast39.py 使用选择时刻的观测，学习相对原学生以及相对后续阈值规则的成对收益。未来规则会选择哪个动作只进入训练目标，当前选择器只能看到当下规则。全程教师结果可作拟合的附加监督。运行时不调用教师，也不会同时展开多条真值轨迹。
- train 内的按格留出只表示选择器层面的诊断。辅助模型已经接触过首批拟合数据。readlive37.py 逐步重放冻结选择器选择到的实际后缀，可用于重算历史记录中的拟合任务。不应将这类结果作为新场景的部署成功率。
- 预先冻结的筛选条件见 SELECTION_ZH.md。development、focus_dev 的 I 与 T 用 population.py 运行，J 用 evaluate34.py 模型名 组名 运行。每个提交筛选的候选都要模拟两组。account39.py 组名 模型名列表 核对原始记录并作描述性拆分。confirm36.py 模型名列表 只给出规则分数，附加 --freeze 将唯一研究候选锁入 freeze/confirm.json，禁止覆盖。任何新的拟合设想不能继承既有确认分区的结论。
- 确认分区只允许此单一候选。先生成 I 与 T 再执行 evaluate34.py confirm 组名，复查命令为 account39.py 组名 confirm。lineage39.py 在 archive 及两组既有配对后缀审计均完成后汇总 463 例与 530 例历史任务。主检验和描述性比较的分工见 protocol.md 和 ENDPOINTS_ZH.md。

## 对历史独赢任务的进一步复飞

优先使用 reflight39.py 对拟合分区中原教师独赢的全部 166 个任务另从 0 秒复飞，同一冻结策略不得访问已知结局。完成后核对决策、请求、认证和实际轨迹能否与相应的训练分支逐条吻合。待 archive 完成后用 lineage39.py --direct 生成 reports/win_sets39_full 的完整历史对照。此时整个 463 和 530 的并集均有独立启动的飞行记录，涉及训练的 166 例仍然标注为拟合内案例。

bridge39.py 将剩余速度裕量、提前保留制动余量和末段双变量调节放到同一个可观测的规则中。rule 为直接使用，increment、veto、screened、evidence 对同一规则作回报驱动的修订。所有方法共用相同的离线响应估计。选择器的回报证据和强规则的命中数需要分别报告。
