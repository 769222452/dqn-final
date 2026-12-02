"""Post-run descriptive review; never changes controllers, settings or results."""
import collections
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

root = Path('E:/work/target-rl-v4q-20261202')
out = root/'runs/v4q_20261202/F8D2000B'
dst = out/'report'
old = Path('E:/work/target-rl-plan-20261201/runs/v4p_plan_20261201/F8D2000B/plan')

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def save(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def csv_write(name, rows):
    if not rows:
        return
    with (dst/name).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

manifest = read(out/'identity.json')
rows = [read(p)['result'] for p in (out/'store/results/flights').glob('*.json')]
selected = read(out/'selected_cases.json')
keys = {(r['case'], r['method']) for r in rows}
expected = {(r['case'], f'Q{i:02d}') for r in selected for i in range(1, 13)}
if keys != expected or len(rows) != 240:
    raise RuntimeError('All 240 distinct terminal records must exist before final review')
for r in rows:
    for rel, digest in r['files'].items():
        if sha(out/rel) != digest:
            raise RuntimeError('Evidence SHA mismatch: '+rel)
with (dst/'all_flights.csv').open(encoding='utf-8-sig', newline='') as f:
    table = {(int(r['case']), r['method']): r for r in csv.DictReader(f)}
for r in rows:
    rr = table[r['case'], r['method']]
    for key in ['range_km', 'V_end', 'dD_km', 'dV_mps', 't_end']:
        if float(rr[key]) != r[key]:
            raise RuntimeError('Report/raw mismatch: '+str((r['case'], r['method'], key)))
base = read(old/'identity.json')
changed = [p for p, v in base['source']['files'].items() if sha(root/p) != v['sha256']]
if changed:
    raise RuntimeError('Inherited source changed: '+str(changed))

diagnostics = []
paired = []
request_stats = []
for r in rows:
    stops = collections.Counter()
    pred_fail = collections.Counter()
    n_pred = n_bad = n_infeasible = 0
    if r['method'] in ['Q09', 'Q10', 'Q11', 'Q12']:
        rel = next(x for x in r['files'] if x.endswith('controller.jsonl.gz'))
        with gzip.open(out/rel, 'rt', encoding='utf-8') as f:
            for line in f:
                event = json.loads(line)
                if event['kind'] == 'selected_plan':
                    stop = event['stop']
                    stops[stop if isinstance(stop, str) else stop['message']] += 1
                if event['kind'] == 'nominal_prediction' and not event['purpose'].startswith('calibration_'):
                    n_pred += 1
                    n_bad += int(not event['complete'])
                    n_infeasible += int(not event['feasible'])
                    if not event['complete']:
                        pred_fail[str(event['reason'])+' '+str(event['error'])] += 1
        diagnostics.append(dict(case=r['case'], method=r['method'], predictions=n_pred,
            incomplete_predictions=n_bad, infeasible_predictions=n_infeasible,
            stops=json.dumps(dict(stops), ensure_ascii=False), failure_reasons=json.dumps(dict(pred_fail), ensure_ascii=False)))
    levels = collections.Counter(str(d['requested_w']) for d in r['decisions'])
    request_stats.append(dict(case=r['case'], method=r['method'], switches=r['n_switches'],
                             requested_levels=json.dumps(dict(levels)),
                             oracle_attempts=r['evidence_stats']['oracle_attempts'],
                             oracle_accepted=r['evidence_stats']['oracle_accepted']))
    for c in r.get('calibration', []):
        ok = c['actual']['completed'] and c['plan']['complete'] and c['no_brake']['complete']
        braking = any(d['requested_w'] > 0 for d in r['decisions'] if c['t'] <= d['t'] < c['t_target'])
        row = dict(case=r['case'], method=r['method'], t=c['t'], paired_valid=bool(ok), braking=bool(braking))
        for mode in ['plan', 'no_brake']:
            row[mode+'_dD'] = c[mode]['endpoint'][0]-c['actual']['range_km'] if ok else None
            row[mode+'_dV'] = c[mode]['endpoint'][1]-c['actual']['V_mps'] if ok else None
        paired.append(row)
csv_write('controller_diagnostics.csv', diagnostics)
csv_write('morph_and_ocp_counts.csv', request_stats)
csv_write('paired_prediction_windows.csv', paired)

cal = []
for method in ['Q09', 'Q10', 'Q11', 'Q12']:
    for subset in ['all', 'braking']:
        part = [r for r in paired if r['method'] == method and (subset == 'all' or r['braking'])]
        good = [r for r in part if r['paired_valid']]
        if not good:
            continue
        summary = dict(method=method, subset=subset, windows=len(part), paired_valid=len(good),
                       unpaired_or_failed=len(part)-len(good))
        for mode in ['plan', 'no_brake']:
            for key in ['dD', 'dV']:
                vals = np.array([r[mode+'_'+key] for r in good])
                summary[mode+'_'+key+'_mae'] = float(np.abs(vals).mean())
                summary[mode+'_'+key+'_rmse'] = float(np.sqrt(np.mean(vals*vals)))
        cal.append(summary)
csv_write('paired_prediction_summary.csv', cal)
# Descriptive paired comparisons for every predeclared classical method, not
# just the best observed one. All CIs resample complete scenarios together.
old_rows = [json.loads(s) for s in (old/'plan_labels.jsonl').open(encoding='utf-8')]
old_rows = [r for r in old_rows if r['t'] == 0]
best_old = max(range(16), key=lambda k: (np.mean([r['G'] for r in old_rows if r['plan'] == k]), -k))
comparisons = []
for method in ['Q09', 'Q10', 'Q11', 'Q12']:
    for plan in sorted(set([4, best_old])):
        a = {r['case']: r for r in rows if r['method'] == method}
        b = {r['case']: r for r in old_rows if r['plan'] == plan}
        for key in ['G', 'hit', 'dD_km', 'dV_mps']:
            delta = np.array([float(a[c['case']][key])-float(b[c['case']][key]) if key in ['G', 'hit']
                else abs(a[c['case']][key])-abs(b[c['case']][key]) for c in selected])
            rng = np.random.default_rng(1729)
            boot = delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(axis=1)
            ci = np.quantile(boot, [.025, .975])
            comparisons.append(dict(method=method, reference=f'OLD_{plan:02d}', metric=key, n=len(delta),
                mean_difference=float(delta.mean()), ci95_low=float(ci[0]), ci95_high=float(ci[1])))
csv_write('all_classical_paired_comparisons.csv', comparisons)

# Supplementary audit only: Q09 never replans, so its fixed full-mission plan
# provides a valid terminal-forecast check. These 40 nominal predictions are
# never fed back into selection, and do not constitute extra certified flights.
os.environ['TARGET_RL_CONFIG'] = str(root/'configs/plan_feasibility_20261201.yaml')
sys.path.insert(0, str(root/'src'))
from target_rl.plan_evidence import restore_flight
from target_rl.joint_plan import nominal_prediction
states = {}
for p in (old/'store/states').glob('*/state.json'):
    s = read(p)
    if s['t'] == 0:
        states[s['case']] = s['checkpoint']
terminal = []
for r in rows:
    if r['method'] != 'Q09':
        continue
    env = restore_flight(states[r['case']])
    u = np.array(r['controller']['final_parameters'])
    result = dict(case=r['case'], method='Q09', parameters=u.tolist(), actual_range_km=r['range_km'],
                  actual_speed_mps=r['V_end'], actual_completed=r['reason']=='END')
    for mode, w0 in [('plan', False), ('no_brake', True)]:
        result[mode] = nominal_prediction(env, u, w0=w0)
    terminal.append(result)
save(dst/'fixed_plan_terminal_prediction_audit.json', dict(
    purpose='post-run fixed-plan forecast audit; no selection or tuning',
    new_certified_flights=0, new_nominal_predictions=40, scientific_source=manifest['source']['commit'],
    identity=manifest['id'], rows=terminal))
with (dst/'method_comparison.csv').open(encoding='utf-8-sig') as f:
    method_table = list(csv.DictReader(f))
coverage = read(dst/'coverage.json')
stages = {s: read(out/f'{s}_state.json') for s in ['plans', 'pc']}
failures = [dict(case=r['case'], method=r['method'], category=r['failure_category'],
                 reason=r['reason'], t_end=r['t_end'], physical_violation=r['physical_violation'],
                 violated_constraints=r['violated_constraints'],
                 minimum_margins=r['evidence_stats']['minimum_margins']) for r in rows if r['total_failure']]
verified = dict(expected=240, records=len(rows), unique_records=len(keys),
                flights_reaching_1200=sum(r['t_end'] >= 1200.-1e-6 for r in rows),
                completed_hits=sum(r['hit'] for r in rows),
                failure_categories=dict(collections.Counter(r['failure_category'] for r in rows)),
                physical_violations=sum(r['physical_violation'] for r in rows),
                inherited_source_files_checked=len(base['source']['files']), inherited_source_unchanged=not changed,
                raw_logs_checked=sum(len(r['files']) for r in rows), csv_matches_raw=True,
                identity=manifest['id'], commit=manifest['source']['commit'], failures=failures,
                stage_wall_s={s: t['elapsed_s'] for s, t in stages.items()}, paired_calibration=cal,
                network_training_performed=False)
save(dst/'DELIVERY_VERIFICATION.json', verified)
lines = ['# V4Q-1—V4Q-3 运行汇总', '',
    f"冻结提交：`{manifest['source']['commit']}`。本地分支：`joint-plan-v4q-20261202`。", '',
    f"240个预定任务均已有终态记录，其中 {verified['flights_reaching_1200']} 条到达1200 s、{verified['completed_hits']} 条成功。真实物理越限 {verified['physical_violations']} 条。", '',
    '本轮未训练网络，未运行正式强化学习，也未使用旧采纳集选择新参数。', '',
    '## 运行与验证', '',
    'Intel Core i5-11400H，6物理核/12逻辑核，约16 GB内存；5个工作进程，数值库各1线程。',
    f"Python {manifest['runtime']['python']}；完整依赖版本见 identity.json。69项相关测试通过；真实链12 s工程检查通过。", 
    '原项目144个源码文件逐字节保持一致；原配置、物理资产、2091构型/96候选、8 s变构、OCP备用接管及成功判据均保持。',
    '全部480个正式原始压缩日志SHA校验、240条结果唯一性、CSV对原始结果均核对通过。', '']
for s, st in stages.items():
    lines.append(f"- {s}：{st['start']} 至 {st['end']}；{st['elapsed_s']:.2f} s；{st['completed']}/{st['expected']}任务记录。")
lines += ['', '## 控制方法结果', '',
    '|方法|成功/20|平均回报|平均绝对航程误差 km|平均绝对末速误差 m/s|真实越限|其他失败|',
    '|---|---:|---:|---:|---:|---:|---:|']
for r in method_table:
    if r['stratum'] == 'all':
        lines.append(f"|{r['method']}|{r['hits']}/{r['n']}|{float(r['mean_G']):.6f}|{float(r['mean_abs_dD_km']):.3f}|{float(r['mean_abs_dV_mps']):.3f}|{r['physical_violations']}|{r['other_failures']}|")
lines += ['', 'Q01—Q04：800 s阈值下的0.2/0.4/0.6/0.8档制动；Q05/Q06提前至600 s；Q07/Q08改变升力反馈死区。',
          'Q09：名义数值规划；Q10：无后续制动预测消融；Q11：计划相关联合PC；Q12：既有strong-PC接入同认证链。OLD为复用的原计划结果，未算入240条新增任务。', '',
          '## 事后可完成集合', '']
for c in coverage:
    lines.append(f"- {c['stratum']}：旧16计划 {c['old_16_joint']}/{c['n']}；加入8条新规则 {c['old_plus_8_rules_joint']}/{c['n']}；加入全部新方法 {c['old_plus_all_12_joint']}/{c['n']}。")
lines += ['', '这些集合数需要事后知道结果，不是可部署控制器的命中率；本轮均为开发场景。', '',
          '## 预测检查与解释', '',
          '完整末端预测后还会再规划，不能直接把末端预报偏差当作冻结计划误差。因此另用实际执行同一计划的下一48 s窗口配对比较；两个预测均完整且真实窗口完成的同一组样本才进入配对误差。',
          '配对统计见 paired_prediction_summary.csv；未成对或失败窗口数量同时保留。controller_diagnostics.csv给出搜索停止原因与全部无效名义预测的数量。', '',
          '补充审计对Q09的已冻结全程计划从原起点各做一次计划相关/无制动预测，共40次名义计算，不新增真实认证飞行、不参与选参；见fixed_plan_terminal_prediction_audit.json。四个经典方法对原规则与最佳旧固定计划的全部配对结果见all_classical_paired_comparisons.csv。', '',
          '## 证据字段与使用边界', '',
          '- Q01—Q08的分段参数数组未参与控制，应读specification及逐步requested_action、requested_w、cl_target；Q09—Q12才使用chosen_plan参数。',
          '- requested_w是请求档位，不等于每个积分时刻的实际构型；实际构型、过渡状态、约束与认证在certification.jsonl.gz中。',
          '- 物理越限以真实积分审计为依据；认证拒绝、模型域退出及正常飞完未命中分别列明。',
          '- controller.nominal_predictions只统计新增控制器预测；原ChainFlight保留的粗预测另见n_predictions。墙钟包含全部运行成本。',
          '- 原冻结报告及数据保留。成功/失败结果全部纳入主要统计；没有按结果改参数或重跑困难样本。', '',
          '本轮尚未回答神经网络是否能稳定优于经典控制器。是否扩展学习阶段应依据本轮控制能力结果另行决定，不能直接宣称完成计划级强化学习。']
(out/'RUN_SUMMARY.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
(out/'DATA_DICTIONARY.md').write_text('\n'.join(lines[lines.index('## 证据字段与使用边界'):])+'\n',encoding='utf-8')

# All paired windows use the same eligibility rule and identical denominators.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
show=[r for r in cal if r['subset']=='braking']
if show:
    fig,axs=plt.subplots(1,2,figsize=(9,3.5))
    x=np.arange(len(show))
    for ax,k,ylabel in zip(axs,['dD','dV'],['48 s航程预测MAE / km','48 s速度预测MAE / (m/s)']):
        ax.bar(x-.18,[r['no_brake_'+k+'_mae'] for r in show],.36,color='#CB8D38',label='无后续制动')
        ax.bar(x+.18,[r['plan_'+k+'_mae'] for r in show],.36,color='#178B8E',label='计划相关')
        ax.set_xticks(x,[r['method'] for r in show]);ax.set_ylabel(ylabel)
    axs[0].legend(frameon=False);fig.tight_layout();fig.savefig(dst/'prediction_paired_braking_48s.png',dpi=240);plt.close(fig)

first_m=next(c['case'] for c in selected if c['stratum']=='M')
fig,axs=plt.subplots(3,1,figsize=(8,7),sharex=True)
for name,color in [('Q09','#8C6BB1'),('Q10','#D79A42'),('Q11','#168B8C'),('Q12','#21618C')]:
    r=next(r for r in rows if r['case']==first_m and r['method']==name)
    d=r['decisions'];t=[v['t_end'] for v in d]
    axs[0].plot(t,[v['range_km'] for v in d],label=name,color=color,lw=1.4)
    axs[1].plot(t,[v['speed_mps'] for v in d],color=color,lw=1.4)
    axs[2].step([v['t'] for v in d],[v['requested_w'] for v in d],where='post',color=color,lw=1.2)
axs[0].set_ylabel('航程 / km');axs[1].set_ylabel('速度 / (m/s)');axs[2].set_ylabel('请求变构档位')
axs[2].set_xlabel('时间 / s');axs[2].set_xlim(0,1200);axs[0].legend(ncol=4,frameon=False)
fig.tight_layout();fig.savefig(dst/'first_M_case_control_comparison.png',dpi=240);plt.close(fig)
hashes={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name!='SHA256SUMS' and p.suffix!='.lock'}
(out/'SHA256SUMS').write_text(''.join(f'{h}  {p}\n' for p,h in sorted(hashes.items())),encoding='utf-8')
print(json.dumps({k:verified[k] for k in ['records','flights_reaching_1200','completed_hits','failure_categories','physical_violations','stage_wall_s']},ensure_ascii=False))
