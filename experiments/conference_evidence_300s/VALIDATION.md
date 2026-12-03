# 验证记录

日期：2026-12-03。本目录新增工具采用 Python 3.11.5、NumPy 1.26.4、PyYAML 6.0.3、pytest 9.1.1 验证。
所有测试使用 `SYNTHETIC_FIXTURE` 标识的合成数据，未进入科学结果目录。

命令：

```text
python -B -m pytest -c experiments/conference_evidence_300s/tests/pytest.ini --confcutdir experiments/conference_evidence_300s/tests experiments/conference_evidence_300s/tests -q
```

结果：**32 passed in 1.84s**。未运行生产测试套件，未导入飞行或学习模块。
新增 schema 初次自检发现一个 JSON 右括号遗漏，已修正并新增 schema 读取回归测试；该问题不涉及原项目文件或科学数据。

实际只读审查与分析命令已成功执行，详细输出在 reports/：

```text
python -B experiments/conference_evidence_300s/audit_sources.py
python -B experiments/conference_evidence_300s/analyze_existing_results.py
python -B experiments/conference_evidence_300s/report_resources.py
python -B experiments/conference_evidence_300s/verify_outputs.py
```

数据输入只读；原始 git 跟踪文件相对基础提交无改动。输出文件只允许写入本新增目录，已有不同内容不覆盖。
资源观测时间、可用内存与 git 当前提交为当次观测，不要求跨时间不变；已有结果分析和固定随机种子统计要求重建一致。
已重新读取全部输入，重算 REPORT.json 与 54 条 RESULTS_LONG.json，规范化 JSON 比较完全一致（REBUILD_IDENTICAL）。

关键覆盖：预期清单漏/重/额外案例、空冻结清单、混合数据用途/物理/时长、前后时刻区分、提前/后续失败、
常值 CL 换形、集成与训练种子区分、合法策略差异与非法共同条件差异、完成矛盾、非有限数、损坏 gzip、
不可读来源、确定性统计及禁止向旧文件目录写输出。

最终逐文件复核及其适用边界见 `reports/DELIVERY_VERIFICATION.json`。
工具验证通过不等于四组科学比较成立；正式四组和独立 300 s 任务仍分别 BLOCKED/NOT_READY。
