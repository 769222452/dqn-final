# 运行后的验证脚本修正

首次执行`python experiments/conference_ndi/verify_results.py`时，验证脚本误读`EVALUATION_STARTED.json`，实际入口写入的是`EVALUATE_STARTED.json`，因此产生FileNotFoundError。

只修正验证脚本的读取文件名。未改变控制器、开发/测试参数、原始飞行、运行身份或冻结文件；没有重跑科学实验。验证报告同时记录原运行提交中的验证脚本SHA256和修正版SHA256。全部其他运行时文件必须继续与原identity.json完全一致。

执行实验的代码提交为`c5432d6a0c01fe39f323553334bb4a5d54b6d863`；该提交的运行入口和控制器是原始可复现版本。
