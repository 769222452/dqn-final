# V4R 恢复试验交付核验

本目录保留原有交付脚本的三目录和六目录两种流程。仅使用 Python 3.11 标准库，输入目录只读，无需导入飞行代码。以下示例在本目录运行，路径为示例。旧档复查只用 `check` 或 `--check-only`。

## 六目录的过渡回放补充复核

`resume_review_20261212.py` 使用 `--base` 下的六个目录。名称由脚本的 `ROOT_NAMES` 定义，包括 P1、P2、首次过渡回放、替代回放、首次封存记录和复核目录。

**复查已封存档案**时，以下命令兼容旧版 /1 和新版 /2。它复核交付清单、校验和、完整文件集合、长度和 SHA-256。新版还核对原核验凭证。缺少清单或校验和时直接报错，不会重新封存或补写历史文件。

```powershell
python -B resume_review_20261212.py check --base X:/archive --delivery X:/archive/v4r_delivery_20261212
```

**创建新交付**前，准备好 P1 原始 `evidence_manifest.json`、P2 的 `RANK_AUDIT_ZH.md` 和 `screened_candidates.csv`、复核目录的 `RESULTS_ZH.md` 以及其余证据。若已有 `postprocess_recovery.json`，其内容必须和重新核验结果一致。原回放记录内的绝对路径也须与输入位置匹配。交付目录须独立于所有输入。

```powershell
$verified = python -B resume_review_20261212.py verify --base X:/archive --delivery X:/new_delivery | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw "核验失败" }
python -B resume_review_20261212.py seal --base X:/archive --delivery X:/new_delivery --receipt-sha256 $verified.receipt_sha256
python -B resume_review_20261212.py check --base X:/archive --delivery X:/new_delivery
```

核验前后分别清点六个目录，比较全部文件，再将核验结论和文件清单一起写入新目录的 `VERIFIED_INPUTS.json`。请独立保留核验时输出的 `receipt_sha256`。封存时用该摘要核验凭证，重新比对每一份输入和报告。新增、删除、改名或内容变化均会阻止发布。交付清单落盘后再逐文件复核，最后写入校验和。校验和缺失的中断现场需要保留并人工排查。

## 三目录的正常收尾

仅适用于 P1 后处理正常完成的批次。三个目录及交付位置必须显式提供。

```powershell
python -B verify_and_seal.py --p1 X:/p1 --p2 X:/p2 --transition X:/transition --delivery X:/new_delivery
python -B verify_and_seal.py --check-only --p1 X:/p1 --p2 X:/p2 --transition X:/transition --delivery X:/new_delivery
```

首条命令在一次调用中完成核验与封存。需要等待后处理时可将首条命令的脚本名换为 `wait_and_seal.py`。同一个目录仅允许启动一次等待进程。它会在遇到 `HALTED` 或核验失败时停止。

## 临时夹具测试

```powershell
python -B -m unittest discover -v
```

所有测试只使用临时目录。文件哈希用于发现内容变化，无法单独证明原始报告的科研结论或替代外部可信签名。
