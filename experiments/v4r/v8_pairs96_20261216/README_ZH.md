# 冻结第八代学生的 24 对场景交换

打开 report_ZH.html 可以逐对查看。报告根目录的 history 包含 800 个历史配对和 43 个命中结局变化，results 包含本次 96 条结果和 24 对交叉归因。trial/evidence.tar.gz 包含原始数据和重放依据，trial/trial-logs.tgz 包含作业日志与资源记录。code 目录中的 planned96_not_run.csv 是开算前的原始清单，执行结果以 results/outcomes96.csv 为准。

## 实验口径

每对包括一个历史未决目标 H 和一个第八代已成功目标 C。两个字母中的第一位代表目标，第二位代表场景。HH、CC 各为原始场景，HC、CH 交换目标所处的整套环境。沿用种子 17 的冻结第八代权重。两种目标采样层均允许变构。原 1200 秒任务、两项终点容差、原链约束、轨迹审计、真实 OCP 备用、8 秒过渡以及该版本前视关闭的配置均保持一致。教师沿原采集流程作影子标注，不接管学生策略，不更新任何参数。

24 个困难目标来自原 120 个两组历史都未命中的案例里属于拟合折的部分。依照上次按历史差距和采样层分组的 24 对清单，不用本轮结局再选样。交叉会同时改变初态、气动偏差和沿程扰动。只有同一目标、同一场景、同一任务条件的成功才可计作该原任务的成功。

采集提交 84e48e62c14caa47d18f3d43c123316873d39f8c。云端源 ce9b98f8796396622d75f8ebaaaa1d35577384ab。旧档案源 c00645aaee7a3bb51bcc41a42d0d390f08fea94f。运行作业 39585598，48 核，44 个工作进程。首次提交命令返回调度器消息异常，复查作业已入队，重复提交检查在再次申请前退出。该批仅有一个作业，未重新计算科学失败。

## 数据复核

在本仓库包含本试验的审计分支和原有依赖环境中执行。设置 $bundle 为已解压结果包的绝对路径，$project 为原项目审计工作树，$new 为全新输出目录。压缩包没有复制全量原历史档案、环境、模型和气动数据库。历史身份及哈希检查需要本机留存的原输入。

```powershell
$env:PYTHONPATH = "$project/src;$project"
$env:TARGET_RL_CONFIG = "configs/v4r_decision_restart_s23.yaml"
$arc = "D:/cloud_results/v4r_paired17_diagnosis_39560232_20261216"
$train = "D:/work/v4r-paired17-20261215/app/train.json"
New-Item -ItemType Directory -Path $new -ErrorAction Stop
python -B -m pytest -q -p no:cacheprovider tests/test_v8_pairs96.py tests/test_v8_pairs96_audit.py
python -B -m experiments.v4r.v8_pairs96_20261216.history $arc "$new/history"
python -B -c "import sys,pathlib;from experiments.v4r.teacher_pairs32_20261216.audit import unpack;unpack(pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]),sys.argv[3])" "$bundle/trial/evidence.tar.gz" "$new/raw" c2901fa7802067c4ecebe7f6489080918f81a561f468531d74df980a10ebeadd
python -B -m experiments.v4r.v8_pairs96_20261216.audit --root "$new/raw/results" --archive $arc --train $train --index 677ce75b957d70b152a2d7138e81d663e485919019ee5bf246e81ddb43dc18f2 --out "$new/results"
python -B -m experiments.v4r.v8_pairs96_20261216.report $new
```

history 只读取原训练数据。audit 对每例验证输入、案例身份和结果，检查重放的初始标识、完整轨迹、策略请求、执行证据、终点和回报。计时不要求相同。按原样记录任何重放偏差，偏差组合不作交叉归因。交叉统计只描述本轮事后挑选的样本。近距离子集、初速正负、回报和纳入分层的额外统计为探索性描述。

所有代码和结果仅供项目内复核。执行复核不会训练、提交或申请算力。
