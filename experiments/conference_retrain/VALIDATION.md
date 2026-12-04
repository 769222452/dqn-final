# 启动前验证记录

2026-12-04，本机 Windows：新增实验测试 44 passed（10.65 s）。覆盖场景隔离、全部策略冻结、原 rollout 与分支标签等价、失败留档、身份拒绝、断点恢复、报告缺失案例与 PDF/PNG 渲染。

历史学习、认证执行链、OCP目标与代理相关回归：62 passed，2 failed（128.36 s）。两项失败分别为 `test_contracts` 和 `test_v16_qualification_unchanged_and_refuses_boundary_smoothing`，均为原测试将 Windows 的反斜杠路径与字面正斜杠字符串比较；没有修改原测试或生产代码。云端 Linux 作业首先重新执行这些测试，任何失败均停止，测试通过才生成正式标签。

真实教师接口预检两例均保留：t=18 s 的样本 Pre 求解成功但全计划审计拒绝；t=1095 s 的样本 Pre/Post 求解和独立审计均通过，耗时 6.094 s。这不是正式代理资格或强化学习训练结果。357 条开发飞行的142800条上下文读取成功，预先固定1500条、完整初态分组1050/225/225。

云端现有环境：Python 3.11.18、NumPy 1.26.4、SciPy 1.17.1、CasADi 3.7.2、PyYAML 6.0.3、pytest 9.1.1、Matplotlib 3.11.2。正式作业再核对来源包、48 CPU affinity/cgroup配额及数值环境身份；新模型还必须通过资格和两条完整1200 s认证飞行才允许扩大训练。
