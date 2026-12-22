"""Training-only audit of observed one-intervention opportunities. Never roll out or fit a model."""
import argparse
from collections import defaultdict
from statistics import fmean
from tempfile import TemporaryDirectory, mkdtemp
from .protocol import (
    ROOT, PREV, PILOT, MAIN, EDGES, TIMES, WO, W, CL, PARENT_SHA, CASES, original,
    check, keys, identity, read, unpack, file_sha256, task_code, Path, csv, json, os,
)

FAMILIES = ('r', 'w', 'joint', 'edge')
ALL = 'any'
CONTROL_TIMES = {45312078: 96, 45312000: 804, 45312020: 1104}


def compare(k, stage, t, stop, tag, a, b, reported):
    """Compare the committed controls only on the common suffix, never pad an aborted flight."""
    row, alt = a['row'], b['row']
    check(b['case'] == a['case'] == CASES[k] and CASES[k]['split'] == 'fit', 'case drift')
    original.evidence(alt, CASES[k])
    gain = alt['G'] - row['G']
    i, j = int(t // 12), int(t // 3)
    check(abs(gain - reported) < 1e-12 and a['requests'][:i] == b['requests'][:i]
          and a['steps'][:j] == b['steps'][:j] and a['execution'][:j] == b['execution'][:j]
          and a['plans'][:i // 4 + 1] == b['plans'][:i // 4 + 1], 'bad prefix or return')
    check(a['certified_cl_values'] == b['certified_cl_values'], 'different certification grids')
    x, y = a['execution'], b['execution']
    steps = cl_diffs = geo_diffs = cl_window = geo_window = 0
    for q, s in zip(x[j:], y[j:]):
        check(q['t'] == s['t'], 'divergent execution clock')
        if not (q['committed'] and s['committed']):
            continue
        change_c = q['certified_cl'] != s['certified_cl']
        change_g = (q['source'], q['target']) != (s['source'], s['target'])
        steps += 1
        cl_diffs += int(change_c)
        geo_diffs += int(change_g)
        if q['t'] < stop:
            cl_window += int(change_c)
            geo_window += int(change_g)
    family = 'edge' if tag == 'edge' else tag[:-1]
    check(family in FAMILIES, 'unknown action')
    return dict(k=k, stage=stage, t=t, stop=stop, family=family, tag=tag,
                hit=row['hit'], candidate_hit=alt['hit'], d_hit=int(alt['hit']) - int(row['hit']),
                base_G=row['G'], candidate_G=alt['G'], dG=gain,
                base_range_error=row['dD_km'], after_range_error=alt['dD_km'],
                base_speed_error=row['dV_mps'], after_speed_error=alt['dV_mps'],
                category=alt['failure_category'], physical=alt['physical_violation'],
                failed=alt['failed'], common_committed_steps=steps,
                unpaired_steps=abs(len(x) - len(y)) + min(len(x), len(y)) - j - steps,
                cl_changed_steps=cl_diffs, geometry_changed_steps=geo_diffs,
                window_cl_changed_steps=cl_window, window_geometry_changed_steps=geo_window)


def previous(k, check_hash):
    path = PREV / 'train' / f'{k}.json.gz'
    check(file_sha256(path) == check_hash, f'previous raw checksum {k}')
    d = unpack(path)
    check(d['run'] == original.run_id() and d['k'] == k, f'previous identity {k}')
    a = d['flight']
    check(a['case'] == CASES[k] and a['row']['seed'] == k and a['row']['t_end'] == 1200,
          'missing parent observation')
    original.evidence(a['row'], CASES[k])
    e = d['event']
    check(('alternative' in d) == ('advantage' in d) == bool(e), 'previous pair missing')
    pairs = []
    if e:
        t = int(e['t'])
        alt = d['alternative']
        i = t // 12
        check(e['alt'] == original.neighbor(t, e['raw_w'], e['a'])
              and e['a'] == a['requests'][i]['action']
              and e['alt'] == alt['requests'][i]['action'], 'previous action mismatch')
        tag = 'w+' if e['alt'] > e['a'] else 'w-'
        pairs.append(compare(k, 'previous', t, t + 12, tag, a, alt, d['advantage']))
    return a, pairs


def load_case(k, a, run, sample):
    path = ROOT / 'parents' / f'{k}.json.gz'
    parent = unpack(path)
    check(parent['k'] == k and parent['run'] == run and parent['base']['policy'] == PARENT_SHA,
          'bad reference identity')
    base = parent['base']
    original.equivalence(a, base)
    check(all(base[name] == a[name] for name in ('case', 'requests', 'plans', 'execution', 'steps')),
          'different baseline')
    check(tuple(e['obs']['t'] for e in parent['events']) == TIMES, 'missing opportunity clock')
    tasks = {}
    for e in parent['events']:
        t = e['obs']['t']
        check(e['obs']['prior_action'] == base['requests'][t // 12]['action'], 'bad original action')
        if t in MAIN:
            check(e['actions'], 'empty regular opportunity')
        else:
            check(t in EDGES and len(e['actions']) == int(e['obs']['level'] != e['obs']['old_w']),
                  'phase opportunity mismatch')
        for plan in e['actions']:
            tag = plan['tag']
            f = task_code(k, t, tag) + '.json.gz'
            check(tag in WO and f not in tasks and plan['start'] == t and (tag == 'edge') == (t in EDGES),
                  'duplicated or invalid candidate')
            tasks[f] = e, plan
        if k in PILOT and t == CONTROL_TIMES[k]:
            tasks[task_code(k, t, 'noop') + '.json.gz'] = e, None
    seal = ROOT / 'resolved' / f'{k}.json'
    manifest = read(seal) if seal.is_file() else None
    if not sample or manifest is not None:
        check(manifest and manifest['k'] == k and manifest['run'] == run
              and manifest['parent'] == file_sha256(path) and set(manifest['files']) == set(tasks),
              f'missing or inconsistent ledger {k}')
    rows = []
    for name, (e, plan) in tasks.items():
        path = ROOT / 'tails' / name
        if sample and not path.is_file():
            continue
        if manifest:
            check(file_sha256(path) == manifest['files'][name], f'branch checksum {name}')
        s = unpack(path)
        t = e['obs']['t']
        tag = plan['tag'] if plan else 'noop'
        check(s['k'] == k and s['run'] == run and s['t'] == t and s['tag'] == tag and s['plan'] == plan
              and s['fingerprint'] == e['fingerprint'] and s['flight']['policy'] == PARENT_SHA, name)
        b = s['flight']
        if plan is None:
            original.equivalence(base, b)
            check(base['steps'] == b['steps'] and s['advantage'] == 0, 'restart drift')
            continue
        first = b['requests'][t // 12]
        check(first['action'] == plan['initial_action'] and first['base_action'] == e['obs']['prior_action'],
              'incorrect first action')
        for q in b['requests']:
            check(('intervention' in q) == (t <= q['t'] < plan['end']), 'wrong intervention interval')
            if 'intervention' in q:
                ac = q['action']
                check(q['intervention'] == tag and q['requested_w'] == W[ac % len(W)]
                      and q['delta_cl'] == CL[ac // len(W)]
                      and ac % len(W) - q['base_action'] % len(W) == plan['dw'], 'command drift')
        rows.append(compare(k, 'current', t, plan['end'], tag, base, b, s['advantage']))
    return rows, set(tasks)


def aggregate(rows):
    """Each case gets one vote. Mean dG averages candidates per state, then states per case."""
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[r['k']][r['t']].append(r['dG'])
    case_values = [fmean(fmean(x) for x in by_time.values()) for by_time in grouped.values()]
    def ids(condition):
        return sorted({r['k'] for r in rows if condition(r)})
    recovered = ids(lambda r: r['d_hit'] > 0)
    lost = ids(lambda r: r['d_hit'] < 0)
    check(not set(recovered).intersection(lost), 'inconsistent original outcomes')
    out = dict(n_cases=len(grouped), n_pairs=len(rows), n_states=sum(map(len, grouped.values())),
               n_base_miss=len(ids(lambda r: not r['hit'])), n_base_hit=len(ids(lambda r: r['hit'])),
               n_rescue=len(recovered), n_loss=len(lost), rescue_ids=recovered, loss_ids=lost,
               mean_dG_case=fmean(case_values) if case_values else None,
               n_positive=len(ids(lambda r: r['dG'] > 0)), n_negative=len(ids(lambda r: r['dG'] < 0)),
               n_all_zero=len(ids(lambda r: True)) - len(ids(lambda r: r['dG'] != 0)),
               n_failed=len(ids(lambda r: r['failed'])), n_physical=len(ids(lambda r: r['physical'])))
    for field in ['cl', 'geometry', 'window_cl', 'window_geometry']:
        out['n_' + field + '_changed'] = len(ids(lambda r: r[field + '_changed_steps'] > 0))
        out['pairs_' + field + '_changed'] = sum(r[field + '_changed_steps'] > 0 for r in rows)
    for sign in ['positive','negative','zero']:
        out['pairs_' + sign] = sum(('positive' if r['dG'] > 0 else 'negative' if r['dG'] < 0 else 'zero') == sign
                                  for r in rows)
    return out


def save_table(folder, name, rows):
    check(rows, 'empty summary')
    with (folder / f'timing_{name}.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: ' '.join(map(str, v)) if isinstance(v, list) else v for k, v in r.items()})


def draw(folder, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.font_manager import fontManager
    fonts = {font.name for font in fontManager.ttflist}
    font = next((f for f in ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'Source Han Sans SC']
                 if f in fonts), None)
    check(font, 'Chinese font missing')
    plt.rcParams.update({'font.family': font, 'pdf.fonttype': 42, 'axes.unicode_minus': False})
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.9))
    fig.subplots_adjust(left=.165, right=.969, bottom=.125, top=.805, hspace=.57)
    dark = '#123a57'
    title = '训练场景中单次干预对任务成败的影响'
    if summary['partial']:
        title += '（部分数据，仅作绘图检查）'
    fig.text(.031, .945, title, ha='left', va='center', color=dark, fontsize=19, weight='bold')
    prev, curr = summary['previous'], summary['current']
    fig.text(.032, .89, f"上轮首次邻档干预覆盖 {prev['n_cases']} 个场景，本轮覆盖 {curr['n_cases']} 个场景。"
             f"每个场景只计一次，允许保持原动作。", color='#455d70', fontsize=11)
    for ax, key, den, label, tint in zip(
            axes, ['n_rescue', 'n_loss'], ['n_base_miss', 'n_base_hit'],
            ['可恢复的原未命中场景', '存在丢失风险的原命中场景'], ['#11756f', '#9b4a37']):
        ax.set_xlim(0, len(TIMES)+1)
        ax.set_ylim(5, 0)
        ax.set_axis_off()
        ax.text(-.165, 1.20, label, transform=ax.transAxes, color=tint, weight='bold',
                va='center', ha='left', fontsize=13)
        times = list(map(str, TIMES)) + [ALL]
        names = ['动压比调整', '阻力档调整', '联合调整', '相位切换修正', '全部类型']
        for col, time in enumerate(times):
            label = time + ' s' if time != ALL else '全部时刻'
            ax.text(col + .5, -.34, label, va='center', ha='center', fontsize=10.5,
                    color=dark, weight='bold' if time == ALL else 'normal')
        for ix, (kind, name) in enumerate(zip(FAMILIES+(ALL,), names)):
            ax.text(-.11, ix+.5, name, va='center', ha='right', fontsize=11, color=dark,
                    weight='bold' if kind == ALL else 'normal')
            for col, time in enumerate(times):
                record = summary['cross'][time][kind]
                n, d = record[key], record[den]
                rate = n/d if d else 0
                x = col + .015
                y = ix + .035
                ax.add_patch(Rectangle((x, y), .97, .93, color='#f1f4f7' if d else '#f9fafb', lw=0))
                if d and n:
                    # Saturation reflects the proportion, without comparing unpaired denominators.
                    power = .16 + .84 * (rate ** .5)
                    ax.add_patch(Rectangle((x, y), .97, .93, color=tint, alpha=power, lw=0))
                strong = kind == ALL or time == ALL
                ax.text(col+.5, ix+.5, f"{n} / {d}" if d else '—', va='center', ha='center', fontsize=11,
                        color='white' if rate > .26 else (dark if d else '#8999a5'),
                        weight='bold' if strong else 'normal')
        ax.axvline(7, color='#9eb1c0', linewidth=.9)
        ax.axhline(4, color='#9eb1c0', linewidth=.9)
    fig.text(.033, .066, "每格为至少一个候选改变成败的场景数 / 该组有实际对照的场景数。横线表示无可比数据。",
             fontsize=10.7, color='#455d70')
    fig.text(.033, .029, "末行和末列分别对场景取并集。图中为事后观察到的可能性，不能作为学习策略的命中成绩。",
             fontsize=10.7, color='#455d70')
    for ext in ('png', 'pdf'):
        fig.savefig(folder / f'timing_coverage.{ext}', dpi=205, facecolor='white')
    plt.close(fig)


def run(sample=False):
    run_id = identity()
    fit = keys('fit')
    check(len(fit) == len(set(fit)) == 120 and set(PILOT)==set(CONTROL_TIMES), 'wrong experiment')
    hashes = read(ROOT / 'protocol.json')['training_sources']
    check(set(hashes) == set(map(str, fit)), 'previous training ledger')
    parents = {p.name for p in (ROOT/'parents').glob('*.json.gz')}
    selected = [k for k in fit if f'{k}.json.gz' in parents]
    if not sample:
        check(parents == {f'{k}.json.gz' for k in fit}, 'expected all 120 parents')
        check({p.name for p in (ROOT/'resolved').glob('*.json')} == {f'{k}.json' for k in fit},
              'expected all 120 completion records')
    else:
        selected = selected[:12]
    prior, current, cases, expected = [], [], [], set()
    for k in selected:
        a, old = previous(k, hashes[str(k)])
        new, names = load_case(k, a, run_id, sample)
        expected.update(names)
        prior.extend(old)
        current.extend(new)
        r = a['row']
        requests = a['requests']
        ticks = [q for q in requests if q['t'] >= 48 and q['t'] % 48 == 0]
        check(len(ticks) == 24, 'missing 48 s correction')
        floor = not old and r['dD_km'] < -5 and all(q['requested_w'] == 0 for q in ticks)
        w0, w1, w2 = [requests[t//12]['requested_w'] for t in (792,804,816)]
        edge = [s for s in new if s['t'] == 804]
        best = max(new, key=lambda z: z['dG'], default=None)
        worst = min(new, key=lambda z: z['dG'], default=None)
        cases.append(dict(k=k, hit=r['hit'], dD_km=r['dD_km'], dV_mps=r['dV_mps'],
            previous_opportunity=bool(old), previous_t=old[0]['t'] if old else None,
            previous_dG=old[0]['dG'] if old else None,
            previous_rescue=any(s['d_hit']>0 for s in old), previous_loss=any(s['d_hit']<0 for s in old),
            n_pairs=len(new), n_times=len({s['t'] for s in new}),
            n_rescue_options=sum(s['d_hit']>0 for s in new), n_loss_options=sum(s['d_hit']<0 for s in new),
            rescue=any(s['d_hit']>0 for s in new), loss=any(s['d_hit']<0 for s in new),
            best_t=best['t'] if best else None, best_tag=best['tag'] if best else None,
            best_dG=best['dG'] if best else None, worst_dG=worst['dG'] if worst else None,
            floor7=floor, w792=w0, w804=w1, w816=w2, edge_dG=edge[0]['dG'] if edge else None,
            edge_after_hit=edge[0]['candidate_hit'] if edge else None,
            edge_after_dD=edge[0]['after_range_error'] if edge else None,
            edge_after_dV=edge[0]['after_speed_error'] if edge else None))
    check(current, 'no real branches found')
    if not sample:
        check(expected == {p.name for p in (ROOT/'tails').glob('*.json.gz')}, 'branch completeness')
        check(len(prior) == 111 and len(current)+len(PILOT) == len(expected)
              and sum(s['hit'] for s in cases) == 95, 'original training cohort changed')
    low = {s['k'] for s in cases if s['floor7']}
    online_edge = {s['k'] for s in cases if s['w792']==0 and s['w804']==.2}
    missed = {s['k'] for s in cases if not s['previous_opportunity']}
    low_rows = [s for s in current if s['k'] in low]
    if not sample:
        check(len(low)==7 and low <= online_edge and len(online_edge)==36, 'unexpected phase history')
    def panel(rows):
        return {str(t): {kind: aggregate([r for r in rows if (kind == ALL or r['family'] == kind)
                                         and (t == ALL or r['t'] == t)])
                         for kind in FAMILIES+(ALL,)}
                for t in TIMES+(ALL,)}
    cross = panel(current)
    total = cross[ALL][ALL]
    prev = aggregate(prior)
    groups = []
    def group(name, rows):
        result = aggregate(rows)
        groups.append(dict(group=name, **result))
        return result
    group('previous', prior)
    for t, cs in cross.items():
        for kind, stats in cs.items():
            groups.append(dict(group=f'current/{t}/{kind}', **stats))
    low_stats = group('low7', low_rows)
    low_family = {f: group('low7/'+f, [s for s in low_rows if s['family']==f]) for f in FAMILIES}
    edge_stats = group('edge_0_to_02', [r for r in current if r['t']==804 and r['k'] in online_edge])
    low_edge = group('low7/804', [r for r in low_rows if r['t']==804])
    low_stats.update(ids=sorted(low), by_family=low_family, edge804=low_edge)
    curr_missed = group('no_previous_action', [r for r in current if r['k'] in missed])
    report = dict(schema='joint17.training_opportunities.v1', run=run_id, parent=PARENT_SHA,
        partial=sample, n_parents=len(cases), n_parent_hits=sum(s['hit'] for s in cases),
        previous=prev, current=total, low7=low_stats, edge804_zero_to_point2=edge_stats,
        uncovered_previously=curr_missed,
        new_rescue_ids=sorted(set(total['rescue_ids']) - set(prev['rescue_ids'])),
        previous_rescue_not_seen=sorted(set(prev['rescue_ids']) - set(total['rescue_ids'])),
        by_time={str(t):cross[str(t)][ALL] for t in TIMES}, by_family={f:cross[ALL][f] for f in FAMILIES},
        by_tag={tag:group('current/tag/'+tag,[s for s in current if s['tag']==tag]) for tag in WO},
        cross=cross, notes=[
            '训练场景事后潜力诊断。原策略之外每条分支只更改一个时段，不能跨时刻加总优势，也未评价多个修改的组合。',
            'n_cases 为有配对的独立场景数。n_rescue 和 n_loss 是至少有一个候选改变原失败或成功结果的独立场景数。各组取并集，不能相加或将两者相减当成部署收益。',
            'mean_dG_case 在每个状态先平均候选，再对一个场景内的有候选时刻平均，最后在有配对的场景内等权平均。未观测动作不赋零值。',
            'n_cl_changed 按已提交的认证 CL 比较，未测量连续物理升力。n_geometry_changed 比较 3 s 执行记录的来源与目标构型索引对。只比较共同已提交时刻，提前结束单独记录。',
            'n_window 指干预期间，未加 window 时统计至终点。n_ 指场景数，pairs_ 指动作对数。n_positive 与 n_negative 可能重叠。',
            'r 调整阶段动压比并经原反馈生成升力请求，w 更换相邻阻力档，joint 同时调整两者，edge 在相位切换首次请求向前一阻力档靠近一档。',
            '旧方案在首次接近档位边界时只改 12 s。本次改变了候选、时刻与时长，不能将差异归因于单一因素。',
            'low7 为此前无机会、24 个修正时刻均为最低阻力档且飞短超过 5 km 的 7 个场景。804 s 单步控制组只用 792 和 804 s 信息分组，816 s 记录供事后解释。',
        ])
    out = Path(mkdtemp(prefix='joint17_timing_check_')) if sample else ROOT
    with TemporaryDirectory(prefix='joint17_timing_fonts_') as fonts:
        os.environ['MPLCONFIGDIR'] = fonts
        draw(out, report)
    save_table(out, 'branches', prior + current)
    save_table(out, 'cases', cases)
    save_table(out, 'groups', groups)
    (out/'timing_summary.json').write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+'\n',
                                           encoding='utf-8')
    print('sample' if sample else 'complete', out, len(cases), len(current), 'training only')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample', action='store_true', help='Check incomplete data under a temporary output directory.')
    run(parser.parse_args().sample)
