# 最大航程历史结果证据报告

基础：`1a3ace45946f0a0b25e680cc051ba9382d30c669`。状态：DRAFT；没有新飞行或训练。

## 用户指定结果及可复算范围

| 方法 | 原报告平均航程/km | 原报告样本 | 本分支逐例复算 |
|---|---:|---:|---|
| aligned@minimal_first|const0.025 | 2511.933072 | 21 | UNVERIFIED（0 份逐例摘要） |
| aligned@minimal_first|seed101 | 2512.009690 | 21 | UNVERIFIED（0 份逐例摘要） |
| aligned@minimal_first|train_blocks_seed17 | 2513.660541 | 21 | VERIFIED（21 份逐例摘要） |
| aligned@minimal_first|train_pi_seed17 | 2514.036098 | 21 | VERIFIED（21 份逐例摘要） |
| consistent@minimal_first|const0.025 | 2496.003713 | 21 | UNVERIFIED（0 份逐例摘要） |
| consistent@minimal_first|seed101 | 2495.217597 | 21 | UNVERIFIED（0 份逐例摘要） |
| consistent|const0.025 | 2491.882805 | 21 | UNVERIFIED（0 份逐例摘要） |
| consistent|seed101 | 2490.959652 | 21 | UNVERIFIED（0 份逐例摘要） |
| v16@minimal_first|const0.025 | 2456.416932 | 21 | UNVERIFIED（0 份逐例摘要） |
| v16@minimal_first|seed101 | 2467.558655 | 21 | UNVERIFIED（0 份逐例摘要） |
| v16|const0.025 | 2455.380336 | 21 | UNVERIFIED（0 份逐例摘要） |
| v16|seed101 | 2465.108355 | 21 | UNVERIFIED（0 份逐例摘要） |

21 个初态包含 1 个名义点和 20 个扰动初态；不是 21 个独立随机点。
原表 12 组中，10 组在本分支缺少完整逐例结果，不能凭表重建配对置信区间；两组重训练各 21 份摘要均可复算均值。

## 贡献归因

- `v16_RL_minus_v16_constant_km`：+9.728020 km（已有汇总表算术）。
- `execution_layer_at_constant_CL_km`：+56.552737 km（已有汇总表算术）。
- `retrained_pi17_minus_aligned_constant_km`：+2.103026 km（已有汇总表算术）。
- `retrained_blocks17_minus_pi17_km`：-0.375557 km（已有汇总表算术）。

执行层贡献与 RL 增益分开。RL 重训练每种算法只有 seed17，五个网络成员不等于五次训练。
松弛非线性优化数值仅作数值参考；本次不将其重新认证为全局物理上界。

## 300 s 观察窗口

读取 54 份逐例摘要；12 份有精确窗口记录。
42 份重训练摘要没有逐步日志，因此无法恢复其 300 s 状态。其余日志按 pre_context.x 对应 t_start_s、range_m 对应 t_end_s 读取。
现有采样热流可计算 0.5 s 左端点累计值；没有完整独立审计证据时，窗口约束有效性仍为 UNVERIFIED。
原任务在窗口后失败仍保留此前记录；窗口前失败不补造终态。

## 四组对照

C_F、C_M、R_F、R_M 尚无冻结、身份完备的逐案例清单。正式比较 BLOCKED；常值 CL 不可命名为固定外形。
有轨迹的常值 CL 案例确实观测到换形。原归档含不同执行层、内环及策略，不自动作为同条件四组。

## 七训练种子历史复核（独立于 improve 单种子结果）

| 种子 | 40 个扰动初态平均差/km | 原记录 DONE |
|---|---:|---:|
| 17 | +3.069584 | 40/40 |
| 23 | +5.509419 | 40/40 |
| 41 | +5.957767 | 40/40 |
| 59 | -52.923204 | 39/40 |
| 83 | +8.445065 | 40/40 |
| 97 | +8.139710 | 40/40 |
| 101 | +9.870407 | 40/40 |

保留全部种子的等权均值：-1.704465 km。seed59 的认证拒绝保留，未改称物理超限。
原 DONE 缺少终止时间及原始轨迹复核，不等于本次独立验证成功。描述性区间按种子与共享场景交叉重采样，不能把 280 个单元当独立样本。

原始引用、哈希、缺失字段原因、全部逐例记录见同目录 JSON/CSV。
