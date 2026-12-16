# 32 场景教师建议配对诊断

本实验仅使用历史种子 17 的训练折。云端运行程序来自独立分支 v4r-outcome-audit-20261216 的 ea2bd00d678c92c83fc8bb55ae5e2d5b2201a304，执行环境沿用 ce9b98f8796396622d75f8ebaaaa1d35577384ab。没有恢复原 48 核训练、训练新网络、更新学生权重或打开最终测试集。

## 样本与决策位置

冻结的 audit_panel.json 来自前一轮监督审计，内容摘要 c5a0f82c87613287157d987dd1256a749c55d982801d9410d499be50bbf2003f。原名单 32 个互不相同的扰动场景各保留一个案例。仅根据 R1–R3 的拟合折分组，每组 8 例。事后核对有 14 例满足“R1–R9 从未命中、每轮有合格修正”。这 14 例只用于分层说明，不能把其比例当作 128 例的总体效应。

- 初始计划。在 t=0 学生实际输出和同状态教师初始目标之间作一次配对。所有案例均有初始计划。
- 后续修正。从 R9 顺序取第一条资格为 ACCEPTED_IMPROVEMENT 的修正，不按仿真回报选动作。学生保留当前输出，教师分支采用经过验证的训练目标，保持分支沿用上次学生计划。核对位置在查看新分支的回报前固定。
- 未提供合格改动的 6 例保留初始配对，并在修正表标注 NO_QUALIFIED_CHANGE。没有可用改动不等于零优势。教师未裁剪的原建议另存，不将该建议的资格转移给另一条建议。
- 当前决策后均由冻结 v9 在各自的新状态上闭环续接。每个分支从同一完整快照和控制器记忆恢复。比较的三个回报差是同一组结果的不同对照。不同位置的差值不能相加。

## 证据与分析

run.py 接收 --history、--panel、--out、--workers 和 --source。history 指包含 app/train.json 和原 results 的历史实验根。输入身份由 protocol.py 以及原批次的模型、配置、依赖和记录哈希共同锁定。压缩结果逐文件独占写入。发生数值或工程错误时停止，不替换失败样本。

reference.py 读取原始 R9 批次，将历史学生的结局、计划、请求、执行和状态轨迹摘要取出。archived_labels.py 提取训练集内学生实际输出和可用教师目标的差异。两份只读导出文件对应本次测量，按归档字节验签。若重新导出，压缩时间戳可能不同，需独立核对解压内容后另立归档身份。

audit.py 检查完整分母以及快照、角色、终点、逐步轨迹和学生重放的一致性。重放发生漂移的配对保留原始记录但排除出有效比较，失败分类不作合并。analysis.py 在每一类比较中按完整场景重采样 10,000 次，随机种子为 17。分布区间只描述当前样本。零方差样本不能用于断言总体零风险。support.py 把历史拟合身份和新标签的观测哈希配对，拟合表中的重复记录只表示训练池内存在，不表示实际梯度更新次数。

publish.py 使用冻结归档生成本次特定结果的中文说明和离线图表，并对正文引用的数量设核验。若结果与说明不符，先用 audit.py 输出全部原始统计，人工复核解释。正文核验不参与飞行或样本选择。

## 本地重复审核

在仓库根目录和原项目 Python 3.11 环境中运行。RAW 指已核对压缩包哈希后解出的 results 目录，PRIOR 指原始 39575225 审计结果目录，含 complete.json、audit_panel.json、training_cases.csv、historical128.csv 和 label_audit.csv.gz。REPORT 必须为新目录。

```bash
export PYTHONPATH=src:.
M=experiments.v4r.teacher_pairs32_20261216
python -B -m pytest -q -p no:cacheprovider tests/test_teacher_pair*.py
python -B -m "$M.publish" --root "$RAW" --ref "$REF" --prior "$PRIOR" --labels "$LABELS" --out "$REPORT"
```

REF 为本次的 reference.json.gz，LABELS 为 rows9.json.gz。交互页面 paired32.html 使用本地内嵌数据，不发送请求。原始训练、配对证据和模型不随 Git 提交。
