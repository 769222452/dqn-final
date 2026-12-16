# V4R 单因素配对评价与历史重放

在本地解压后打开 report_ZH.html。页面支持离线选择 48 个案例，显示逐项替换结果。report_ZH.md 为静态版。原始实验使用独立的种子 17 归档，未更新权重或读取最终测试集。48 个原始目标来自拟合子集。43 个跨代翻转案例属于历史训练面板，含内部留出折，仅作历史重放。所有统计保留完整分母。

## 数据位置

- audit/evidence128.csv 记录 128 个案例各自的原条件成功记录和本轮覆盖。未抽中的行保留空值。原案例的成功记录与替换条件下的成功分列。
- audit/outcomes368.csv 给出所有仿真，audit/one_factor240.csv 为五类单因素配对。H 是困难案例，C 是成功对照。每项均从原始条件出发。不同条件下的命中数不能累加得到策略成功率。
- audit/coverage48.csv 给出逐目标汇总。audit/speed_direction48.csv 的 dv 表示初速相对共同名义值的偏移，单位为 m/s。
- audit/changes43.csv 记录翻转案例及两代重放。audit/historical_streaks.csv 与 audit/streak_groups.csv 分别为分组原始记录和分组结果。
- audit/summary.json 和 audit/field_check.json 包含统计结果与跨平台密度场复核。飞行由云端原程序完成，Windows 本机仅复核。最大密度比绝对差约为 6.66×10⁻¹⁶。没有断言不同平台整条轨迹逐位相同。
- trial/evidence.tar.gz 含本次原始清单、证据与索引。trial/parent96.tar.gz 为上一轮交叉实验。trial/studyf1.tgz 与 trial/trial-logs.tgz 是本次采集包和云端日志。trial/fieldcheck.py 与 trial/fields.json.gz 给出云端密度场复核程序及其输出，未触发额外飞行。
- code 目录保留该实验新增模块和测试，versions.json 给出版本。SHA256SUMS 逐文件列出摘要。复核依赖同一仓库的历史模块与原始档案，压缩包不含整个训练仓库、虚拟环境及历史全部权重。

## 运行记录

作业 39586628 于北京时间 2026 年 12 月 16 日 18 时 31 分 43 秒至 18 时 40 分 42 秒运行，48 核，44 个工作进程。退出码为 0，错误日志为空。单因素试验中有一次物理越限，已计入统计。作业结束后资源已释放。控制配置、任务终点容差和认证执行链沿用下列归档。

- 采集提交 fafb72daca7bfa0f0be6e6a28c7dd41e9cdb1f09
- 云端物理源码 ce9b98f8796396622d75f8ebaaaa1d35577384ab
- 旧归档源码 c00645aaee7a3bb51bcc41a42d0d390f08fea94f
- 证据包 SHA-256 57053540968781ea61ce08711f407db740d29a6d0698034ed2e37d02dfac9e5e
- 证据索引 SHA-256 036fbed6d9acafa559677b303105806949c38c35c3e88c8318f17a1788218808

## 离线复核

在本地分支 v4r-outcome-audit-20261216 的仓库根目录使用原 Python 3.11 环境。将下列命令中的路径变量指向两份原始归档解压后的 results 目录、原始种子 17 档案、冻结训练清单和本次密度场复核文件。输出目录须为新目录，以保留原证据。

```bash
export PYTHONPATH=src:.
export TARGET_RL_CONFIG=configs/v4r_decision_restart_s23.yaml
python -B -m experiments.v4r.factor24_v8_20261216.audit \
  --root "$CURRENT_RESULTS" --previous "$PARENT_RESULTS" \
  --archive "$HISTORICAL_ARCHIVE" --train "$TRAIN_JSON" \
  --index 036fbed6d9acafa559677b303105806949c38c35c3e88c8318f17a1788218808 --out "$NEW_REVIEW"
python -B -m experiments.v4r.factor24_v8_20261216.fields "$CURRENT_RESULTS/manifest.json" "$FIELD_GZ" "$NEW_REVIEW"
python -B -m experiments.v4r.factor24_v8_20261216.report "$NEW_REVIEW"
```

仅重建报告时，可直接对解压后的 audit 目录运行最后一条命令。离线检查不重新训练或飞行。密度场差异计数随平台而变。报告中的跨平台说明对应本次 Windows 与云端 Linux 环境。
