# 气动数据库复用核查

本机逐数组核查：`data/F8D2000/p2_grid.npz` 与 `data/BrakeLadder/p2_grid.npz` 按库顺序拼接后，与 `data/geometry_f8d2000b/aerodynamics/p2_grid.npz` 的 geometry_ids、CL、CD_pressure、usable_p2、Mach与攻角坐标逐项完全相同。共2091构型、18个Mach节点、20个攻角节点。原始数值并未在线重复生成。

两条使用路径：

- `src/target_rl/aero.py:build_tables/tables`：给高层名义快速终点预测使用。离线/首用计算离散Mach与目标CL的阻力上下界、固定阻力及排序档位，保存在 `runs/cache/`；在节点间使用线性插值。各worker首次启动可能重复读取或竞争构建同一缓存。
- `src/certified_flight/aero.py:AeroDatabase`：认证执行链使用全部2091构型。在当前连续Mach先作PCHIP，再对攻角方向PCHIP，通过原38次二分求指定CL对应攻角。每个状态会变化，原始节点表并不包含这个连续条件下的逆解。认证候选可行性和实际构型还要保持原平局顺序。

因此，相同基础数据不意味着这些在线运算可以用快速表直接代替；那会改变插值误差、选形和认证判断。本次保持其区别。

已经复用的精确工程优化（deecaea）：Mach多项式先切当前区间再索引，避免全Mach系数复制；完整有序候选判断避免多余高级索引；`equal_lift`按精确浮点Mach/CL键缓存且返回私有副本；固定对照只反求锁定行，同时保留全库单调性检查、38次二分和子集路径。没有扩大近似缓存、减小构型库或以快速模型替代真实执行。

尚未实施的机会：worker和PCHIP系数初始化复用、持久化进程池、更细粒度精确公共中间量缓存。是否值得改取决于这次无前视配置的实测占比；之前前视开启的86–87%耗时比例不能直接当成本次剩余瓶颈。没有对未测试的优化宣称倍数。

完整局部证据保存在本机运维目录的 `aero_array_check.json`、`tests_full.log`、`smoke/`，含原始数据SHA、开发飞行完整轨迹和受控OCP记录。本次无前视开发飞行只检查可运行性，不作安全必要性消融或RL性能结论。
