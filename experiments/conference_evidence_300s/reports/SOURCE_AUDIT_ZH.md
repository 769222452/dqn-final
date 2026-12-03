# 历史最大航程版本静态核查

基础提交：`1a3ace45946f0a0b25e680cc051ba9382d30c669`。原有文件变化：[]。
构型表 298 个、唯一 ID 298 个、张量 [298, 18, 20]。有效候选数 298。
轴与 ID：VERIFIED；快照文件哈希：VERIFIED。
实际支持域：{'mach': [3.5, 8.25], 'alpha_deg': [-1.0, 12.0]}；配置声明：{'mach': [3.5, 9.25], 'alpha_deg': [-2.0, 12.0]}。
原始几何 MAT 298 份；本次核验身份，没有逐一检验共同前缘。

## 代理绑定

| 模型 | 四项哈希 |
|---|---|
| data/surrogate/controller.json | MATCHED |
| experiments/improve/surrogate_aligned_local/models/surrogate_aligned/controller.json | MATCHED |
| experiments/improve/surrogate_aligned_local/models/surrogate_aligned_r0/controller.json | MATCHED |
| experiments/aoa_fix/surrogate_local/models/surrogate_consistent/controller.json | MATCHED |
| experiments/aoa_fix/surrogate_local/models/surrogate_consistent_r0/controller.json | MATCHED |

## 方法与归档

1200 s 最大航程，12 s CL 决策、3 s 认证执行、8 s 数值变构。默认标签干预后重放名义 CL 调度；不是 V4R 冻结父策略闭环延续。
常值 CL 不锁定外形。全部 298 构型进入等升力查询；实际轨迹只使用部分构型不等于候选库被缩小。
两份训练 state.json 存在 omitted 占位，不能据此完整恢复网络和原始标签。
原协议时长耦合保持原样；独立 300 s 任务 NOT_READY。本次没有生成新飞行或新训练结果。
