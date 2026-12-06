# G42 离线规划＋TVLQR 与完整方法比较

本次为用户2026-12-06授权的独立补充实验，已在本机执行。物理和历史结果未修改，未申请云端资源。

- 经典基线：固定G42、离线300秒最大航程参考、TVLQR在线反馈。没有RL、30秒前视、执行前认证、后置修正、OCP代理或应急接管。
- 完整方法：直接复用2026-12-05已冻结的7个种子在40个未见初态上的原始评价结果。
- 开发阶段为名义加8个独立初态、3个预设R，共27次飞行；在测试前冻结参数。评价41次（名义1＋测试40）。未按测试结果调整控制器。
- 经典基线完成16/40，失败24/40（动压越限19、气动Mach域退出5）；完整方法每个种子40/40完成。
- 共同完成的16个初态，完整方法平均多飞3.358870 km；失败案例未计为300秒航程，全部保留。
- 名义基线702.165956 km；完整方法7种子均值705.164416 km。
- 计算125.05秒（含初始化），其中规划97.23秒、开发整定11.39秒、冻结评价14.22秒。此时间不包含编码和复核；不能与不同机器的RL用时直接计算加速比。

**该结果说明本次固定参考TVLQR方案不如完整系统；它不是对所有经典方法的否定，也不能把变构和安全保护差异归因于RL。** 参考轨迹紧贴名义约束，TVLQR不主动约束全过程；更强的鲁棒/约束控制需另设开发实验。

## 报告与图表

- [完整中文报告](results/report/REPORT_ZH.md)
- [跨初态对比图](results/report/cross_initial_classical_comparison.png)
- [矢量PDF](results/report/cross_initial_classical_comparison.pdf)
- [配对CSV，含失败和全部种子](results/report/paired_cases.csv)
- [数值与身份验证](results/NUMERICAL_VERIFICATION.json)
- [全部原始规划/开发/测试轨迹](results/)
- [规划及飞行完整控制台日志](run_console.txt)
- [5项单测输出](TEST_RESULTS.txt)

对比输入cases.csv来源于`conference-300s-g42-results-20261205`，原SHA256为`815dae22f3f2269b4d8603510ab04ebc102807ba1f17df64825b4210cc81466a`。

源码在`experiments/conference_classical/`。预先固定参数见PROTOCOL.json；历史任务来源389bce66802d498a0ab8c3f707d81ed4801c94af。运行身份文件记录本机原始绝对路径；源文件、配置、气动表逐项哈希已验证。

重画图表：

```bash
python experiments/conference_classical/report.py --out evidence/conference/20261206_g42_classical/results --existing evidence/conference/20261206_g42_classical/comparison_inputs
```

原始0.5秒执行轨迹与0.1秒被动评分不同：评分只判定并终止已越限案例，不修改控制。全部68条开发/评价轨迹首末执行段复算一致；7处线性化与五点有限差分最大绝对差6.03e-7；名义跟踪恢复参考。最初验证采用过小差分扰动导致大航程坐标相减的消减误差，验证器改用五点差分；实验和控制器没有改变。
