"""Training support by region and single-policy evaluation on the full rectangle."""
from collections import Counter, defaultdict

from . import coverage_design as plan, curriculum_source, evidence, report, sequential_report
from .contract import c, check, digest, pc


def check_source(history):
    for g in range(plan.ORIGIN+1):
        for split,n in [('fit',40),('hold',8)]:
            counts=Counter(x['cell'] for x in history if x['generation']==g and x['split']==split)
            check(counts==dict.fromkeys(plan.CENTER,n),'unverified center training counts')
    check(len(history)==(plan.ORIGIN+1)*192,'unexpected historical split')


def tile_counts(visits):
    counts={k:Counter() for k in plan.TILES}
    for a in visits:
        if a['split']!='fit':
            continue
        tile=a['tile']
        check(plan.TILES[tile]['cell']==a['cell'],'invalid tile assignment')
        h=counts[tile]
        h['fit']+=1
        h['labelled_tasks']+=int(a['used']>0)
        h['teacher_only_usable']+=int(a['teacher_hit'] and not a['student_hit'] and a['used']>0)
        h['raw_labels']+=a['raw']
        h['used_labels']+=a['used']
    return {k:dict(v) for k,v in counts.items()}


def check_labels(batch,diag,g):
    """Recount from source labels, independently of the learner. Fields are unique."""
    rows={a['case_id']:a for a in diag['visits']}
    check(len(batch)==len(rows)==len(diag['visits'])==plan.FIT+plan.HOLD,'visit count')
    for p in batch:
        key=p['case']['case_id']
        t,s=p['teacher']['row'],p['student']['row']
        labels=p['student']['labels']
        use=[int(t['hit'] and len(labels)>=2 and label[3] in pc.TRAINABLE_LABEL_STATUSES)
             for label in labels]
        expected=dict(case_id=key,split=p['split'],cell=p['cell'],tile=p['tile'],
                      teacher_hit=t['hit'],student_hit=s['hit'],raw=len(labels),used=sum(use),
                      plan=use[0],correction=sum(use[1:]))
        check(rows.pop(key,None)==expected,'wrong effective supervision')
    for split in ('fit','hold'):
        v=[a for a in diag['visits'] if a['split']==split]
        totals=diag['per_round'][f'{g}_{split}']
        check(len(v)==totals['flights'] and sum(a['used'] for a in v)==totals.get('used',0)
              and sum(a['raw'] for a in v)==totals['raw_labels'],'training counts disagree')


def summarize(diag,r,snapshot):
    """Never infer a usable label from a teacher hit alone."""
    by_cell=defaultdict(list)
    for row in diag['visits']:
        if row['split']=='fit':
            by_cell[row['cell']].append(row)
    check(set(by_cell)==set(snapshot['groups']),'missing regional sample')
    result=[]
    for k,items in sorted(by_cell.items()):
        retained=snapshot['fit_metrics'][k]
        hit=lambda a:a['teacher_hit'] and not a['student_hit']
        used=sum(x['used']>0 for x in items)
        only=sum(hit(x) and x['used']>0 for x in items)
        counts=Counter(a['tile'] for a in items)
        check(len(items)==retained['n'] and set(counts)==set(plan.CELLS[k]['tiles']),
              'missing fit tile')
        row=dict(round=r,region=k,tiles=plan.AREA[k],prior_center=plan.PRIOR[k],fit=len(items),
                 total_fit=snapshot['fit_totals'][k],fit_per_tile=snapshot['fit_totals'][k]/plan.AREA[k],
                 retained_hits=retained['hits'],retained_failed=retained['failed'],
                 retained_physical=retained['physical'],mastery=plan.old._mastered(retained),
                 both_hit=sum(a['teacher_hit'] and a['student_hit'] for a in items),
                 teacher_only=sum(hit(a) for a in items),
                 student_only=sum(a['student_hit'] and not a['teacher_hit'] for a in items),
                 both_miss=sum(not a['student_hit'] and not a['teacher_hit'] for a in items),
                 with_labels=used,teacher_only_with_labels=only,
                 raw_labels=sum(a['raw'] for a in items),
                 plan_labels=sum(a['plan'] for a in items),
                 correction_labels=sum(a['correction'] for a in items),
                 correction_tasks=sum(a['correction']>0 for a in items),
                 no_labels=used==0,no_teacher_only_example=only==0)
        for head in ('plan','correction'):
            support=diag['weights']['train_'+head]['support'].get(k,{})
            row[head+'_weight']=support.get('mass',0.)
            row[head+'_current_weight']=support.get('new_mass',0.)
        result.append(row)
    return result


def validate_history(history,frozen):
    check(len(history)==plan.ROUNDS and digest(history)==frozen['history_sha'],'history changed')
    latest=retained=curriculum_source.MODEL
    d=plan.depths()
    prior=plan.PRIOR.copy()
    accepted=[]
    rounds=[]
    tiles=[]
    for r,e in enumerate(history,1):
        check(e['generation']==r and e['fit_generation']==plan.ORIGIN+r and e['depths']==d
              and e['collector']==latest and e['champion_before']==e['progression_model']==retained
              and sequential_report._sha(e['candidate']),'lineage drift')
        fit=plan.allocate(d,r,'fit',prior)
        n=sum(plan.allocate(d,r,'admit',prior).values())
        gate=e['gate']
        accepted_now=gate['accepted']
        a,b=gate['parent_metrics'],gate['candidate_metrics']
        for m in (a,b):
            sequential_report._summary(m,n)
        sequential_report._summary(e['collector_metrics'],plan.FIT+plan.HOLD)
        check(accepted_now is (not gate['reasons']) and
              gate['rescued']-gate['lost']==b['hits']-a['hits'] and
              e['new_flights']==2*(plan.FIT+plan.HOLD+n)+plan.FIT*int(latest!=retained),
              'invalid admission or flight count')
        for k,v in fit.items():
            prior[k]+=v
        check(prior==e['fit_totals'] and len(e['coverage'])==len(fit)
              and {x['region']:x['fit'] for x in e['coverage']}==fit
              and all(x['total_fit']==prior[x['region']] for x in e['coverage']),
              'invalid cumulative sampling counts')
        allocation=e['tiles']
        check(set(allocation)==set(plan.TILES),'incomplete tile accounting')
        for k in plan.CELLS:
            subtotal=[allocation[z].get('fit',0) for z in plan.CELLS[k]['tiles']]
            check(sum(subtotal)==fit.get(k,0) and max(subtotal)-min(subtotal)<=1,'invalid tile quota')
        for z,item in sorted(allocation.items()):
            cell=plan.TILES[z]['cell']
            xmin,xmax,ymin,ymax=plan.TILES[z]['bounds']
            tiles.append(dict(round=r,tile=z,region=cell,opened=cell in fit,range_lo=xmin,range_hi=xmax,
                              speed_lo=ymin,speed_hi=ymax,**{key:item.get(key,0) for key in
                              ('fit','labelled_tasks','teacher_only_usable','raw_labels','used_labels')}))
        nxt,blocks=plan.expansion(d,r,e['core_fit'],e['fit_metrics'])
        check(nxt==e['next_depths'] and blocks==e['blockers'],'invalid growth')
        latest=e['candidate']
        if accepted_now:
            accepted.append(r)
            retained=latest
        check(retained==e['champion_after'],'wrong retention')
        rounds.append(dict(round=r,**d,regions=len(fit),tiles=sum(plan.AREA[k] for k in fit),
                           fit=sum(fit.values()),hold=plan.HOLD,admission=n,flights=e['new_flights'],
                           parent_hits=a['hits'],candidate_hits=b['hits'],accepted=accepted_now,
                           retained=retained,reasons='|'.join(gate['reasons'])))
        d=nxt
    check(frozen['accepted']==accepted and frozen['models']=={'champion':retained}
          and frozen['applied']==retained and frozen['depths']==d
          and frozen['teacher_sha']==c.teacher_model()['sha256'],'incorrect frozen policy')
    return rounds,tiles


def render(points,rows,history,frozen):
    rounds,tiles=validate_history(history,frozen)
    check(set(rows)=={'champion'} and points==plan.sample(plan.depths(plan.LIMIT),0,'evaluation')
          and digest(points)==frozen['panel_sha'],'wrong rectangle evaluation')
    source=rows['champion']
    index={a['case_id']:a for a in source}
    check(len(index)==len(source)==len(points)==plan.EVAL_N,'incomplete evaluation')
    opened=set(plan.active(frozen['depths']))
    limits=evidence.audit.validate_paired_config(c.CFG)
    groups=defaultdict(list)
    cases=[]
    for p in points:
        case=p['case']
        row=index.get(case['case_id'])
        check(row is not None and case['scenario_id']==row['scenario_id'],'unpaired task')
        evidence._row(row,case,'champion',frozen,limits)
        k=p['cell']
        direction=p['direction']
        part='opened' if k in opened else 'unopened'
        group='corners' if direction in plan.CORNERS else 'axes' if direction in plan.SIDES else 'core'
        for key in ['all',part,group,direction,k,p['tile']]:
            groups[key].append(row)
        cases.append(dict(cell=k,tile=p['tile'],direction=direction,opened=k in opened,
                          policy_sha256=frozen['applied'],**{f:row[f] for f in sequential_report.FIELDS}))
    results=[dict(group=k,**report._metrics(values)) for k,values in sorted(groups.items())]
    counts={a['group']:a for a in results}
    check(all(counts[k]['n']==plan.PER_TILE for k in plan.TILES),'tile denominator drift')
    lines=['# 航程与末速分层课程训练','',
           '本次只评价采纳后冻结的单一模型。不同任务使用不同 L2 扰动，所有未命中及失败均计入分母。',
           f"训练种子 17，采纳轮次 {frozen['accepted']}，开放 {rounds[-1]['tiles']}/100 个等面积小格。",
           '每个小格按预定分布独立评价 12 个任务，未开放部分也纳入全域汇总。各组有重叠，不能相加。',
           '', '| 分组 | 命中 | 命中率 | 95% 区间 | 提前失败 | 物理越限 |',
           '|---|---:|---:|---:|---:|---:|']
    names=dict(all='全域',opened='已开放',unopened='未开放外推',core='中心',axes='四个轴向',
               corners='四角',short_slow='短航程低末速',short_fast='短航程高末速',
               long_slow='长航程低末速',long_fast='长航程高末速')
    for k,label in names.items():
        if k in counts:
            m=counts[k]
            lines.append(f"| {label} | {m['hits']}/{m['n']} | {m['hit_rate']:.2%} | "
                         f"{m['low95']:.2%} 至 {m['high95']:.2%} | {m['failed']} | {m['physical']} |")
    lines.extend(['','区间为逐组 Hoeffding 置信界，仅反映固定模型的任务抽样不确定性。单种子不代表训练重复性。',
                  '90% 为扩区调度阈值。训练覆盖与物理可达性、总体成功率是不同指标。未开展采样方法对照。',
                  'coverage.csv 统计每轮拟合任务及标签，历史中心任务只计入累计列。零示范区域保留。'])
    return {'cases.csv':report._csv(cases),'results.csv':report._csv(results),
            'generations.csv':report._csv(rounds),
            'training_tiles.csv':report._csv(tiles),
            'coverage.csv':report._csv([row for e in history for row in e['coverage']]),
            'report_zh.md':('\n'.join(lines)+'\n').encode('utf8')}
