## 证据字段与使用边界

- Q01—Q08的分段参数数组未参与控制，应读specification及逐步requested_action、requested_w、cl_target；Q09—Q12才使用chosen_plan参数。
- requested_w是请求档位，不等于每个积分时刻的实际构型；实际构型、过渡状态、约束与认证在certification.jsonl.gz中。
- 物理越限以真实积分审计为依据；认证拒绝、模型域退出及正常飞完未命中分别列明。
- controller.nominal_predictions只统计新增控制器预测；原ChainFlight保留的粗预测另见n_predictions。墙钟包含全部运行成本。
- 原冻结报告及数据保留。成功/失败结果全部纳入主要统计；没有按结果改参数或重跑困难样本。

本轮尚未回答神经网络是否能稳定优于经典控制器。是否扩展学习阶段应依据本轮控制能力结果另行决定，不能直接宣称完成计划级强化学习。
