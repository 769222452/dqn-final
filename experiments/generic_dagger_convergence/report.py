"""Machine-derived Chinese report; preserves failures and full denominators."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def create_report(out: Path, cfg: dict, rows: list[dict], per_seed: dict,
                  selection: dict, report: dict) -> None:
    lines = ['# 单区域温控多代 DAgger 收敛性实验', '',
             '## 协议与数据', '',
             f"- 实验身份：`{(out / 'identity.json').name}`；完整参数见 `protocol.json` 与身份清单。",
             f"- 训练：每种子 {cfg['scenario_counts']['train_per_seed']} 个场景，"
             f"{len(cfg['seeds']['training'])} 个独立种子。开发集 "
             f"{cfg['scenario_counts']['development']} 个场景；封存测试集 "
             f"{cfg['scenario_counts']['test']} 个场景。",
             '- 前四个条件按 16 个分层单元均衡抽样，其余参数覆盖预定全范围。训练种子各自独立。',
             '- 每种子 R0 教师采集，此后由前代学生访问状态、教师标注，累计历史数据训练。',
             '- 内部验证场景按种子固定，开发集用于代际选择和经验停止；测试集只在全部模型选择后评价一次。',
             '', '## 训练与停止', '',
             '| 种子 | 训练代数 | 历史最佳代 | 最佳开发成本 | 停止状态 |',
             '|---:|---:|---:|---:|---|']
    for seed, info in per_seed.items():
        lines.append(f"| {seed} | {info['generations_run']} | {info['best_generation']} | "
                     f"{info['best_development_cost']:.6f} | {info['stop']} |")
    lines += ['', f"- 最终模型：种子 {selection['selected_seed']}、第 "
              f"{selection['selected_generation']} 代；模型 SHA-256："
              f"`{selection['selected_model_sha256']}`。",
              '- `EMPIRICALLY_STABLE` 仅表示配置判据下的经验稳定，不表示数学收敛或全局最优。',
              '', '## 封存测试', '',
              f"- 完整分母：{report['test_denominator']} 个场景。",
              f"- 比例控制基线平均成本：{report['baseline_mean_cost']:.6f}；"
              f"数值失败 {report['baseline_numerical_failures']}。",
              f"- 选中学生平均成本：{report['selected_student']['mean_cost']:.6f}；"
              f"数值失败 {report['selected_student']['numerical_failures']}。",
              f"- 学生平均成本 95% 场景重采样区间："
              f"[{report['selected_student']['mean_cost_ci95'][0]:.6f}, "
              f"{report['selected_student']['mean_cost_ci95'][1]:.6f}]；"
              f"基线区间：[{report['baseline_mean_cost_ci95'][0]:.6f}, "
              f"{report['baseline_mean_cost_ci95'][1]:.6f}]。",
              f"- 配对差（基线减学生）：{report['selected_student']['baseline_minus_student']['mean']:.6f}；"
              f"按完整场景重采样的 95% 区间 "
              f"[{report['selected_student']['baseline_minus_student']['ci95'][0]:.6f}, "
              f"{report['selected_student']['baseline_minus_student']['ci95'][1]:.6f}]。",
              f"- 五个独立训练种子的测试平均成本均值："
              f"{report['training_seed_mean_test_cost']:.6f}；种子间标准差："
              f"{report['training_seed_std_test_cost']:.6f}。",
              '', '## 分层测试结果', '',
              '| 单元 | 场景数 | 学生成本 | 基线成本 | 学生数值失败 |',
              '|---:|---:|---:|---:|---:|']
    for cell in report['strata']:
        lines.append(f"| {cell['stratum']} | {cell['n']} | {cell['student_mean_cost']:.6f} | "
                     f"{cell['baseline_mean_cost']:.6f} | {cell['student_failures']} |")
    times = [float(r['generation_wall_seconds']) for r in rows]
    lines += ['', '## 计算与证据', '',
              f'- 共完成 {len(rows)} 个种子—代模型；各代采集、拟合及开发评价墙钟时间合计 '
              f'{sum(times):.1f} s（不含绘图和测试）。',
              '- `generation_history.csv` 保留每代指标和模型哈希；各 `seed_*` 子目录保留全部采集数据、模型、开发集逐场景结果和优化器检查点。',
              '- `final_test_*_cases.jsonl` 保留基线与各冻结种子模型的全部测试案例，包括数值失败。',
              '- 图表均提供 PDF、SVG、PNG；`dataset_coverage.pdf` 展示参数范围与分层占比，`learning_curves.pdf` 汇总代际趋势。',
              '- 研究对象仅为独立建筑温控基准；本结果不能推论为高超声速飞行控制性能。', '']
    (out / 'experiment_report_ZH.md').write_text('\n'.join(lines), encoding='utf-8')
