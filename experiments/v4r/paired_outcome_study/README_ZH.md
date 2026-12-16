# V4R 困难案例监督审计与独立权重对照

本目录只读取训练档案与内部留出数据。默认生成分组账本，显式指定原始记录或紧凑导出后才执行两次离线回归。所有输出使用新目录。没有正式测试、采纳、在线部署或新飞行入口。

## 数据与边界

固定历史实验 c00645aaee7a3bb51bcc41a42d0d390f08fea94f 的种子 17。cohorts.py 校验训练导出包的清单哈希、两组身份、场景折、每轮分母、奖励和结果一致性。只读取 meta、两组 round_00 至 round_09、labels_00 至 labels_09。meta 中捆绑的其他评价不用于拟合、抽样或比较。原始压缩数据与模型不写入 Git。

- R0 变构教师的 145 个认证拒绝案例中，117 例无合格后续修正。首条计划另计。FAILED_HOLD 等未通过核验的行排除出损失，原始状态及缺失原因保留在账本。
- R1–R9 每轮有合格修正且从未成功的 128 例只作事后分析。它们来自 112 个扰动场景，其中 102 例拟合、26 例内部留出。两个问题交集 6 例。
- audit_panel.json 仅用 R1–R3 拟合折选取 32 个不同场景。每类 8 例，按哈希顺序且跨组去重。不能用 R4–R9 的结果或内部留出替换名单。清单本身没有反事实回报。
- v9 实际拟合只用 R0–R8。历史字段 fit_cases 列出全部 7,200 次访问，折划分后实际拟合 5,400 次。程序另核对训练行数、原始折身份、缩放参数以及冻结模型误差。R9 只进事后检查。

## 如何复核

在仓库根目录使用项目 Python 3.11 环境，配置与原始实验一致。下列 Bash 命令中的 ARCHIVE 指历史导出目录，ORIGINAL 指完整历史 results 目录，OUT 指全新输出目录。REPLAY、IMPACT 也应位于输入目录之外。

```bash
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M=experiments.v4r.paired_outcome_study
python -B -m pytest -q -p no:cacheprovider tests/test_outcome_*.py
python -B -m "$M" --archive "$ARCHIVE" --original "$ORIGINAL" --out "$OUT"
python -B -m "$M.followup" --archive "$ARCHIVE" --receipt "$OUT" --out "$REPLAY"
python -B -m "$M.impact" --archive "$ARCHIVE" --receipt "$OUT" --original "$ORIGINAL" --out "$IMPACT"
```

仅复核分组时，第一条实验命令省略 --original。紧凑导出可将 --original 替换为 --compact，程序只接受 visit_hashes.json 所列内容哈希。原始路径会逐层复核模型绑定的 index、逐记录 SHA 和训练批次，再生成同一规范化内容。ARCHIVE 需要 cohorts.sha256、statuses.sha256、上述训练文件和 data/frozen_09.json.gz。followup 额外需要 data/held_09.json.gz。只读已有报告无需原始档案。

## 对照定义与证据

A 复用原始 _train_head。B 仅对合格修正行加权。同一案例的修正合并历史轮次，有改变和保持两类时，各类总权重分别为该例合格行数的一半，类内平分。单一类别维持原权重。两组都使用修正头种子 18、原始归一化、训练预算、相同批次抽样序列以及未加权的内部验证早停。初始头不改。新增权重函数只接收训练案例标识和类别，不读取结果、困难分组或正式测试信息。

验证以相同观测下的归一化回归误差为主。先对每个案例聚合，再在同一场景内平均，最后各场景等权。95% 区间按完整场景进行 10,000 次配对重采样，仅描述单种子固定拟合结果。保留按行 MSE 核对历史值。无有效标签的案例留在覆盖表，无法计入回归误差。方向一致指归一化改动向量点积大于零，零向量另记。历史分组与 R9 为探索性复核，均不代表独立测试。

- label_audit.csv.gz 保留访问、折、标签角色、检查原因、拟合资格、采集策略与观测及目标摘要。disposition 表示进入哪一折的数据池，不等于被优化器抽中的次数。
- comparison.json 与 validation_cases.csv 给出两种拟合的配对结果。两个 regression.json 文件为回归检查点，不能当作完整飞行策略使用。complete.json 最后写入，包含程序、运行与输出身份。
- followup.py 在保存的历史学生 R9 观测上重新算分，同时给出历史结果的排序敏感性。不能由此推断采用新模型后会访问哪些状态。impact.py 输出 128 例逐例结果，拟合折和内部留出分开汇总。
- outcomes.py 独立审计已有 recovery 归档。使用 --input、--experiment-id、--parent-policy-sha256 和 --output。需传入真实清单及冻结父策略身份，核验完整快照、原始结果与轨迹。固定排序与事后最佳分开统计。未评估为缺失，不能写成零优势。旧策略的同名案例不能代替本组配对结果。

本轮的改动限于独立实验目录与新增测试。原运行入口、物理模型、执行及认证逻辑、规则、策略选择和云端历史证据保持不变。
