# 数据处理验证

环境：Python 3.11.5，NumPy 1.26.4，pytest 9.1.1；Windows本机已有虚拟环境。

执行命令（仓库根目录）：

```text
python -B -m pytest -c experiments/conference_evidence/tests/pytest.ini --confcutdir experiments/conference_evidence_300s/tests experiments/conference_evidence/tests experiments/conference_evidence_300s/tests -q
```

结果：**63 passed in 8.23s**。其中新增31项，继承32项。所有测试为合成数据处理测试，未构建真实飞行环境。

覆盖：缺失/额外/重复案例与重复轨迹内容，错误基础版本，早于/晚于300秒的终止，只有终态距离而无完整状态，
阶段热载荷无重计，缺热流不补零，原始SUCCESS缺completed字段的旧格式，真完成矛盾，固定构型全程身份与反证，
相同CL但不同构型，合法策略权重差异，错误物理/任务/场景/数值身份，未配对数据和失败指标不填补，输出范围及无生产模块导入。

初次分析发现4份旧gate摘要没有completed字段；新增只读格式适配及回归测试，原SUCCESS原文保留、完整性分类仍未独立验证。
初次图像检查发现中文字体缺少上标负号，已改为清晰的m/s等单位表示；经验分布使用阶梯图并同时显示完整范围及局部放大，失败长尾保留。
这些修正仅发生在新分析目录，历史源码、配置、科学结果未修改。

另执行verify.py：重新读取原始案例与全部历史输入哈希，核对逐例结果一致性、CSV和PNG/PDF完整性。
实际机器输出见 [artifacts/VERIFICATION.json](artifacts/VERIFICATION.json)。工具校验通过不表示缺失的科学对照已经成立。
