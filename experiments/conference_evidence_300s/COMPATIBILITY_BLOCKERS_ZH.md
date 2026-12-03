# 兼容性与证据缺口

基础：`project-latest / 1a3ace45946f0a0b25e680cc051ba9382d30c669`。
附件旧版指向 V4R 的路径与 2091 构型结论不适用于此基础；未移植 V4R 代码或数据。

| 项目 | 状态 | 当前证据与所缺材料 |
|---|---|---|
| 298 构型数量、ID 与轴顺序 | VERIFIED | 实读 NPZ `[298,18,20]`，与 manifest、action_index 对齐 |
| 运行候选范围 | VERIFIED（静态） | 等升力查询使用全表；未启动飞行证明实际运行日志 |
| 快照和五份代理资产绑定 | VERIFIED/MATCHED | 318 个快照文件校验；模型、snapshot、mission、trajectory 哈希匹配 |
| 所有构型共同前缘 | UNVERIFIED | 298 份 native MAT 确实存在并校验身份；本次不进行几何不变性分析 |
| 变构机构可达性 | UNVERIFIED | 8 s、端点系数混合、all_pairs_assumed 是数值假设 |
| 任务域声明一致性 | BLOCKED（元数据差异） | 配置 Mach 3.5–9.25、迎角 −2–12；实表 Mach 3.5–8.25、迎角 −1–12。不等于已发生外推 |
| 独立 300 s 任务 | NOT_READY | mission 合同、标签终点、时间特征/反变换、代理适用性及新任务结果均未建立 |
| 重训练两组均值 | VERIFIED（算术） | 各 21 份摘要；均值与原报告吻合。包含名义点，需另外展示 20 扰动初态 |
| 其余 10 组 21 点配对复算 | UNVERIFIED | 有原报告及部分名义轨迹，缺完整逐例集合；不能用其他归档同名 seed 补齐 |
| 重训练两组 300 s 指标 | INCOMPLETE | 42 份摘要没有 steps 日志，不能恢复前缀 |
| 全部原始标签及可加载训练策略 | BLOCKED | 两个 state.json 里有 `<... omitted>`；这不是完整模型资产 |
| 训练重复稳定性 | UNVERIFIED | 改进执行层每算法仅 seed17；五集成成员不是五个训练 seed |
| C_F/C_M/R_F/R_M 完整对照 | BLOCKED | 缺冻结逐例清单、固定外形轨迹验证及同条件身份材料 |
| 全过程安全复核 | UNVERIFIED | 摘要及部分起点采样不能取代完整稠密审计；保留原记录判定 |
| 96 核吞吐、完整 ETA | UNVERIFIED | 只有历史分段计时和本机资源观察，不启动负载，不预测账单 |

## 1200 s 迁移依赖

`mission.py` 的 schema/duration 合同、`rollouts.py` 的 MISSION_S、`features.py` 的 t/1200、
`policy.py` 的 ×1200、`surrogate.py` 的剩余时间、`aoa_gate_experiment.py` 的完成判定保持原定义。
逐行定位保存在 SOURCE_AND_ASSET_AUDIT.json 的 duration_couplings。
这些是既有协议，不在此次证据分支中删掉或替换。仅观察旧轨迹前缀不会改变其定义。

## 解释边界

原 improve README 对松弛 OCP 使用了上界措辞，但本次没有全局最优性证书，报告采用“松弛数值参考”。
P2 表的理想等工况减阻不等于闭环航程改善；不用其替代真实固定/变构对照。
本分支完成的是审查、统计和缺失检查，不能作为新 300 s 训练版发布。
