"""Single-training-seed, paired scenario-cluster day report, with exact denominators."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np

from target_rl.plan_identity import IdentityMismatch, _write_once, content_hash, file_sha256
from .report import _summarize, _write_text_once, _plots
from .stage_integrity import verify_evaluation
from .profiles import workload, method_specs, morph_only, is_trust


def attempt_inventory(out):
    """Actual physical attempts, distinct from scheduled/cache-read job counts."""
    counts = Counter(); durations = {}
    for scope in ('training', 'evaluation'):
        for p in sorted((out/scope).glob('*/attempts/*/*.json')):
            r = json.loads(p.read_text(encoding='utf-8'))
            key = r['key']
            kind = ('prefix' if key.get('kind') == 'prefix' else
                    'label' if 'action_id' in key else 'baseline' if key.get('action') == 'baseline'
                    else 'flight' if 'method' in key else 'unknown')
            group = f'{scope}/{p.parents[2].name}/{kind}/{r["status"]}'
            counts[group] += 1
            durations.setdefault(group, []).append(r['wall_s'])
    return dict(counts=dict(sorted(counts.items())),
                wall_s={k:dict(total=float(sum(v)), p50=float(np.median(v)),
                              p95=float(np.quantile(v,.95)), p99=float(np.quantile(v,.99)), maximum=max(v))
                        for k,v in sorted(durations.items())},
                note='Actual attempt records; repeated recovery attempts included. Cache reads do not create attempts.')


def paired(methods, cases, left, right, bootstraps):
    groups = {}
    for c in cases:
        groups.setdefault(c['scenario_id'], []).append(c['case_id'])
    if len(groups) != 64 or any(len(g) != 2 for g in groups.values()):
        raise ValueError('Day interval requires 64 whole paired-target scenario clusters')
    values = np.array([[np.mean([float(methods[left][c][k])-float(methods[right][c][k])
                                 for c in groups[g]]) for k in ('hit', 'G')]
                       for g in sorted(groups)])
    rng = np.random.default_rng(20261203)
    boot = np.empty((bootstraps, 2))
    for i in range(bootstraps):
        boot[i] = values[rng.integers(0, 64, 64)].mean(axis=0)
    return dict(comparison=f'{left} minus {right}', mean_hit_difference=float(values[:, 0].mean()),
                mean_G_difference=float(values[:, 1].mean()),
                descriptive_95pct_two_sided=np.quantile(boot[:, 0], [.025,.975]).tolist(),
                G_95pct_two_sided=np.quantile(boot[:, 1], [.025,.975]).tolist(),
                bonferroni_97_5pct_two_sided=np.quantile(boot[:, 0], [.0125,.9875]).tolist(),
                scenario_clusters=64, independent_fit_seeds=1, both_targets_preserved_within_cluster=True)


def build_day_report(out, manifest, cfg, cases, evaluation, training, estimate):
    out = Path(out)
    methods = verify_evaluation(out, manifest, cfg, cases, evaluation)
    if set(methods) != {s[0] for s in method_specs(cfg)}:
        raise IdentityMismatch('Day requires its complete frozen method set')
    summary = {name: _summarize(rows, 128) for name, rows in methods.items()}
    contrasts = [('rl_morph_s17', 'strong_pc_morph'), ('rl_morph_s17', 'rl_fixed_s17'),
                 ('rl_fixed_s17', 'legacy_fixed'), ('rl_morph_s17', 'legacy_morph'),
                 ('rl_fixed_s17', 'strong_pc_fixed'), ('legacy_morph', 'legacy_fixed')]
    if morph_only(cfg):
        contrasts = [('rl_morph_s17', 'strong_pc_morph'), ('rl_morph_s17', 'legacy_morph'),
                     ('legacy_morph', 'legacy_fixed'), ('strong_pc_morph', 'strong_pc_fixed')]
    comparisons = [paired(methods, cases, a, b, cfg['experiment']['bootstrap']) for a, b in contrasts]
    path = out/'V4R_DAY_REPORT.json'
    if path.exists():
        report = json.loads(path.read_text(encoding='utf-8'))
        if (report.get('sha256') != content_hash({k:v for k,v in report.items() if k!='sha256'}) or
            report['experiment_id'] != manifest['id'] or report['method_summaries'] != summary or
            report['comparisons'] != comparisons or report['training'] != training or
            report['forecast'] != estimate):
            raise IdentityMismatch('Day report differs from verified physical evidence')
        for name, digest in report['files'].items():
            if file_sha256(out/name) != digest:
                raise IdentityMismatch('Day report file changed: '+name)
        return report
    timing = {}
    for p in sorted((out/'day_timing').glob('*.json')):
        r=json.loads(p.read_text(encoding='utf-8'))
        timing[r['stage']]=timing.get(r['stage'],0.)+r['wall_s']
    rounds=[]
    for p in sorted((out/'rounds').glob('*/seed_17/round_*.json')):
        r=json.loads(p.read_text(encoding='utf-8'))
        rounds.append({k:r.get(k) for k in ('morph','index','accepted','reason','label_work',
                     'independent_scenarios','labels_current_parent','train_gate','acceptance_gate',
                     'day_wall_seconds','day_coverage','day_learning')})
    actual_work = attempt_inventory(out)
    budget=json.loads((out/'budget_state.json').read_text(encoding='utf-8'))
    figures=_plots(out, summary, comparisons[:2], [17], morph_only=morph_only(cfg))
    nmethods = len(methods)
    lines=['# V4R 24小时独立协议结果','',
           f'源码：{manifest["source"]["commit"]}；身份：{manifest["id"]}。',
           f'训练状态：{training["status"]}。每权限最多{cfg["v4r"]["max_api_rounds"]}轮，实际见下表；未采纳时保留父策略。',
           '本次为1个独立训练种子（17），每次拟合5个网络；不等于原五种子全实验。',
           f'独立测试：64个新扰动场景×2原目标×{nmethods}方法，128案例/方法；全部{128*nmethods}项完成。',
           ('本次按用户要求关闭30秒前视保护，固定构型RL训练暂缓；所有方法使用同一关闭前视的认证链。其余审计、后置校正和真实OCP保留。本结果不是前视消融，也不代表启用前视时的性能。' if morph_only(cfg) else '30秒前视保护保留。'),'',
           '| 方法 | 命中/128 | 平均回报 | 航程绝对误差 km（飞完） | 末速绝对误差 m/s（飞完） | 真实越限 | 其他失败 | 平均切换 | 总计算 s |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in summary.items():
        lines.append(f'| {name} | {r["hits"]} | {r["mean_G"]:.6f} | '
                     f'{r["mean_abs_dD_completed_km"]} | {r["mean_abs_dV_completed_mps"]} | '
                     f'{r["true_physical_violations"]} | {r["total_scientific_failures"]-r["true_physical_violations"]} | '
                     f'{r["mean_switches"]:.2f} | {r["total_wall_s"]:.1f} |')
    lines+=['','## 训练与采纳','', '| 权限 | 完成轮数 | 采纳轮数 | 逐轮原因 |','|---|---:|---:|---|']
    for name,r in training['result'].items():
        lines.append(f'| {name} | {r["rounds"]} | {r["accepted"]} | {r["reasons"]} |')
    lines+=['','## 分层覆盖与学习诊断','',
            ('外层整场景留出只作通过/拒绝验证，门槛由内层选择；每状态动作行不是独立样本。'
             if is_trust(cfg) else
             '留出统计用于原有门槛选择，不属于独立测试；每状态完整动作表的动作行不是独立样本。')]
    for r in rounds:
        lines.append(f'- {"变构" if r["morph"] else "固定"} 第{r["index"]+1}轮：'
                     f'计划{r["day_coverage"]["planned"]["states"]}状态，可达{r["label_work"]["reachable_states"]}，'
                     f'不可达{r["label_work"]["unreachable_states"]}；'
                     f'覆盖 {r["day_coverage"]}。')
        if r['day_learning']:
            d=r['day_learning'];v=d['selected_metrics']
            lines.append(f'  留出平均真实优势 {v["mean_advantage"]:.6g}；改选比例 '
                         f'{d["decision_change_fraction"]:.4f}；改选中负收益比例 '
                         f'{v["negative_selection_fraction"]:.4f}；状态内平均排序相关 '
                         f'{d["mean_within_state_spearman"]}；遗憾 {v["regret"]:.6g}。')
        lines.append(f'  完整训练门控：{r["train_gate"]}；完整采纳门控：{r["acceptance_gate"]}。')
    lines+=['','## 整场景配对区间','',
            '以下95%区间按64个完整扰动组重采样，每组两个目标一起抽取；只反映场景不确定性。']
    for c in comparisons:
        lines.append(f'- {c["comparison"]}：命中率差 {c["mean_hit_difference"]:.6f}，95%区间 '
                     f'{c["descriptive_95pct_two_sided"]}；回报差 {c["mean_G_difference"]:.6f}，95%区间 {c["G_95pct_two_sided"]}。')
    lines+=['','## 成本与证据','',f'逐阶段累计墙钟秒（含恢复验证）：{timing}。',
            f'报告前累计墙钟 {budget["wall_seconds"]:.1f} s；调度估计核时 {budget["core_seconds"]/3600:.3f}。不是账单金额。',
            '原始逐案例结果、失败分类和完整轨迹在 evaluation/；训练完整表、不可达状态、采纳证据在 training/ 和 rounds/。',
            '提前拒绝只证明不可能通过原门槛，未运行案例不计失败，不报告部分评价的完整成功率。',
            '配置、时间分配及计划工作量在 day_workload.json；目标机实测和预算条件在 day_forecast.json。',
            f'实际物理尝试计数（含恢复尝试，不含缓存读取）：{actual_work["counts"]}。',
            '逐轮子阶段用时、完整动作表与留出覆盖、尝试耗时P50/P95/P99及最大值见 V4R_DAY_REPORT.json。',
            'F/M 是有限计划经验包络内外；物理仍采用全对变构及线性系数过渡，不代表机构或CFD验证。','']
    text='\n'.join(lines)
    _write_text_once(out/'V4R_DAY_REPORT_ZH.md',text)
    report=dict(schema='v4r-day-report/1', status='COMPLETE', experiment_id=manifest['id'],
                source_commit=manifest['source']['commit'], training=training, rounds=rounds,
                method_summaries=summary, comparisons=comparisons, test_cases=128,
                test_scenarios=64, independent_training_seeds=1, ensemble_members=5,
                lookahead_enabled=not morph_only(cfg), fixed_rl_training='DEFERRED' if morph_only(cfg) else 'INCLUDED',
                timing_seconds=timing, budget_at_report=budget, forecast=estimate,
                planned_work=workload(cfg), actual_work=actual_work,
                files=dict(figures, **{'V4R_DAY_REPORT_ZH.md':file_sha256(out/'V4R_DAY_REPORT_ZH.md')}))
    report['sha256']=content_hash(report)
    _write_once(path, report)
    return report
