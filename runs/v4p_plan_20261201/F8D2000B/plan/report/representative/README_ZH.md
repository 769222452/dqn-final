# 代表性飞行轨迹：原始证据的只读提取

## 数据身份

用途：正式独立采纳场景 0；在看到结果前固定该场景和四种方法，不按好坏挑选。

只读取既有 gzip 证据，未运行飞行、OCP、快速预测或额外物理积分。

## 列与口径

- `trajectory_0p5s.csv`：首点和每个 0.5 s RK 步末端。高度、速度、航程、航迹角、Mach、动压、热流、过载、攻角及真实升阻力。
- `CL_actual = L/(q_actual S_ref)`，`CD_actual = D/(q_actual S_ref)`。原始包含密度倍数的 CL/CD 另列保留。
- `decisions_3s.csv`：策略 CL 目标、认证后 CL 指令、请求档位 w、认证/接管次数和原始整段 RK 约束裕度。
- `source_geometry`、`target_geometry`、`blend_fraction` 表示实际执行构型对和 8 s 进度；不把构型编号当成连续物理量。
- `transition_command_locked` 是当前 3 s 周期的新指令锁定标记；`transition_active` 是该 0.5 s 样本时刻是否仍在过渡。
- 0.5 s 采样图不能代替 0.1 s 独立名义审计或全部 RK 样本的真值约束检查；原始证据均保留。
- 边界样本保留上一段末端控制，右侧新命令单独保存在 3 s 决策表。
- 灰色窄带标记发起变构后的 8 s 区间；控制图中的 w 和 λ 是不同量。

## 图与完整性

- `start_rule`：2401 个样本、400 次实际执行、11 次变构；终止 `COMPLETED_MISS`。
- `fixed_G_s0`：2401 个样本、400 次实际执行、11 次变构；终止 `COMPLETED_MISS`。
- `ridge_G_s0`：2401 个样本、400 次实际执行、11 次变构；终止 `COMPLETED_HIT`。
- `mlp_G_s0`：2401 个样本、400 次实际执行、11 次变构；终止 `COMPLETED_MISS`。

所有输入哈希、源代码哈希、方法别名及单位定义见 DERIVATION_MANIFEST.json。
