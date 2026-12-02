# V4R 本地验收记录

环境：Windows，Python 3.11，CasADi 3.7.2，MinGW GCC 8.1.0。此记录不代替目标 Linux 负载验收或完整研究实验。运行前按冻结 SHA-256 清单验证了 346 项既有资产；`doctor` 成功解析全库、分组任务和 336000 条替代后缀理论上限。

使用 `TARGET_RL_CONFIG=configs/v4r_full.yaml`、`CERTIFIED_FLIGHT_REQUIRE_COMPILED=1` 与本机 `.venv`：

- 相关 V4C/V4D/V4E、证据/身份、联合计划与 V4R 行为测试：**93 passed, 88.19 s**。资格 manifest 身份、OS 独占锁、全零优势拒绝、整场景重采样、报告图可重现，以及固定/变构 `LEGACY_RULE` 与原规则前 48 s 动作和状态快照一致性测试包含在内；机器可读记录为 `LOCAL_TESTS.xml`。
- 实际认证环境加载 **2091 个唯一候选**，真实 OCP 备用接管开启。固定构型参数宏动作运行 48 s，实际 3 s 步数 **16**，切换 **0**，源/目标均为 F8D_01351 对应索引。
- 从 L2 场景 21000 的非初始 **48 s** 快照恢复，基线与相同 `LEGACY_RULE` 候选都按完整认证链正常飞到 1200 s；基线 `G=−1.594896660582152`，同动作优势 **0.0**，两支合计墙钟 **411.92 s**。
- 对同场景受控注入一次代理拒绝，执行 12 s：真实双 OCP 尝试/接受各 **1**，pre/post 求解各 **1**，`TRUE_DUAL_OCP_ON_DEMAND` 实际执行 **1**，独立审计拒绝 **0**。该受控检查不能外推为全部任务必定接管成功。
- 预先生成的开发案例 `dev_21000_F`：变构起点规则完整飞到 **1200 s**，`G=−0.36852520631983776`，切换 **53**，分类 `COMPLETED_MISS`，墙钟 **220.06 s**；固定构型完整飞到 **1200 s**，`G=1.0`，切换 **0**，分类 `COMPLETED_HIT`，墙钟 **155.17 s**。这两条是工程通路验证，不能当作 V4R 学习效果或泛化比较。

统一 `run_engineering` 入口又完整执行了相关测试、受控接管和上述同一开发案例的固定/变构飞行，结果均通过。机器可读摘要见 `LOCAL_ENGINEERING.json`；其中两条压缩完整轨迹的 SHA-256 分别为 `23ac81544c5580e7e0855c4aaceb2c528cf341c387ee823bb5df64e76bf3e037`、`9f79a71041ccecd92ce0f9867c7396266717ea487779777aac1b5fc617997aa1`。原轨迹留在本机 `runs/v4r_engineering_local/`，未把开发轨迹当作独立测试结果。

本机 `pytest -q` 全仓尝试在收集 `test_aero_fidelity.py` 时缺少本精简检出的 `experiments/aero_fidelity/family/check_family.py`，尚未得到全仓测试结论。V4R 相关套件独立通过。WSL 分发版可见但本机 WSL 服务未启动，因此干净 Linux 安装与跨平台锁仍需目标机 engineering 验证。

未启动多种子训练、pilot 或独立 test；目前没有可报告的 RL 收益。
