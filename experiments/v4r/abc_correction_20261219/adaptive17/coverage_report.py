"""Training support by region and single-policy evaluation on the full rectangle."""
from collections import Counter, defaultdict

from . import coverage_design as plan, curriculum_source, evidence, report, return_lineage, sequential_report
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


RETURN_COUNTS=('references','branches','skipped','positive','negative','zero','trainable','rescued','lost')


def _return_count(record):
    """Audit full reference flights and executed branches, excluding skipped requests."""
    check(isinstance(record,dict) and sequential_report._sha(record.get('evidence'))
          and isinstance(record.get('updates'),dict)
          and all(isinstance(record['updates'].get(k),dict) for k in ('plan','correction'))
          and isinstance(record.get('summary'),dict),'missing return evidence')
    s=record['summary']
    m=s.get('memory')
    extra=0
    cap=80
    if m is not None:
        from .return_memory import LIMIT
        cap+=2*LIMIT
        check(isinstance(m,dict) and all(type(m.get(k)) is int and m[k]>=0
              for k in (*RETURN_COUNTS[:2],*RETURN_COUNTS[3:],'added','size'))
              and all(sequential_report._sha(m.get(k)) for k in ('before','after','sha256'))
              and m['branches']<=m['references']<=LIMIT
              and m['branches']==m['positive']+m['negative']+m['zero']
              and m['rescued']<=m['positive'] and m['lost']<=m['negative']
              and m['added']==s['rescued'] and m['trainable']<=m['positive']+m['negative'],
              'wrong memory counts')
        a,h=m['statuses'],m['eligible_by_head']
        check(all(type(v) is int and v>0 for v in (*a.values(),*h.values()))
              and set(h)<={'plan','correction'} and sum(h.values())==m['trainable']
              and set(a)<={'unreached','unchanged','used','zero','unsafe_winner','unchanged_request'}
              and sum(a.values())==m['references'] and a.get('used',0)==m['trainable']
              and a.get('unreached',0)+a.get('unchanged',0)==m['references']-m['branches'],
              'wrong memory actions')
        extra=m['references']+m['branches']
    check(all(type(s.get(k)) is int and s[k]>=0 for k in RETURN_COUNTS)
          and s['references']==16 and s['branches']+s['skipped']==4*s['references']
          and s['branches']==s['positive']+s['negative']+s['zero']
          and s['trainable']<=s['positive']+s['negative']
          and s['rescued']+s['lost']<=min(s['references'],s['branches'])
          and type(record.get('flights')) is int
          and record['flights']==s['references']+s['branches']+extra<=cap,'invalid return flight counts')
    for key,total in [('selected',s['references']),('statuses',64),('branch_categories',s['branches']),
                      ('eligible_by_head',s['trainable'])]:
        if key in s:
            counts=s[key]
            check(isinstance(counts,dict) and all(type(n) is int and n>=0 for n in counts.values())
                  and sum(counts.values())==total,'invalid return breakdown '+key)
    if 'statuses' in s:
        check(s['statuses'].get('used',0)==s['trainable']
              and sum(s['statuses'].get(k,0) for k in ('duplicate','unchanged'))==s['skipped']
              and s['statuses'].get('reserved_for_retest',0)==0,
              'return status discrepancy')
    if 'selected' in s:
        hits=s['selected'].get('student_hit',0)
        check(s['lost']<=hits and s['rescued']<=s['references']-hits,'invalid rescue or loss count')
    if 'eligible_by_head' in s:
        check(set(s['eligible_by_head'])<={'plan','correction'},'unknown head')
        for head in ('plan','correction'):
            update=record['updates'][head]
            check(isinstance(update,dict) and update.get('head')==head
                  and type(update.get('n')) is int and update['n']==s['eligible_by_head'].get(head,0)
                  +(m['eligible_by_head'].get(head,0) if m else 0)
                  and type(update.get('changed')) is bool and (update['n']>0 or not update['changed'])
                  and sequential_report._sha(update.get('before_sha256'))
                  and sequential_report._sha(update.get('after_sha256'))
                  and update['changed']==(update['before_sha256']!=update['after_sha256']),
                  'inconsistent return update '+head)
    return record['flights']


def validate_history(history,frozen):
    check(len(history)==plan.ROUNDS and digest(history)==frozen['history_sha'],'history changed')
    hybrid=frozen.get('hybrid',False)
    check(type(hybrid) is bool,'invalid learning profile')
    if hybrid:
        from . import return_learning
        check(frozen.get('return_protocol')==digest(return_learning.SPEC),'return protocol drift')
    else:
        check('return_protocol' not in frozen,'unexpected hybrid specification')
    sources=set()
    rejected=0
    latest=retained=curriculum_source.MODEL
    candidates={latest}
    d=plan.depths()
    prior=plan.PRIOR.copy()
    accepted=[]
    rounds=[]
    tiles=[]
    for r,e in enumerate(history,1):
        # Replay the reset rule from gates, independently of the runtime selector.
        collector=latest
        extra=0
        check(sequential_report._sha(e.get('candidate')),'invalid candidate')
        if hybrid:
            rollback=rejected==return_lineage.REJECT_LIMIT
            if rollback:
                collector=retained
            expected=dict(ledger_parent=latest,collector=collector,weights_from=collector,
                          rollback=rollback,rejected_before=rejected)
            lineage=e.get('lineage')
            check(isinstance(lineage,dict) and lineage==expected
                  and type(lineage['rollback']) is bool and type(lineage['rejected_before']) is int
                  and e['candidate'] not in candidates,'incorrect return lineage')
            candidates.add(e['candidate'])
            extra=_return_count(e.get('returns'))
            receipt=e['returns']['evidence']
            check(receipt not in sources,'reused return evidence')
            sources.add(receipt)
            if rollback:
                rejected=0
        else:
            check('lineage' not in e and 'returns' not in e,'mixed learning profiles')
        check(type(e['generation']) is int and e['generation']==r and e['fit_generation']==plan.ORIGIN+r
              and e['depths']==d and e['collector']==collector
              and e['champion_before']==e['progression_model']==retained,'lineage drift')
        fit=plan.allocate(d,r,'fit',prior)
        n=sum(plan.allocate(d,r,'admit',prior).values())
        gate=e['gate']
        accepted_now=gate['accepted']
        a,b=gate['parent_metrics'],gate['candidate_metrics']
        for m in (a,b):
            sequential_report._summary(m,n)
        sequential_report._summary(e['collector_metrics'],plan.FIT+plan.HOLD)
        check(isinstance(gate['reasons'],list) and accepted_now is (not gate['reasons'])
              and gate['rescued']-gate['lost']==b['hits']-a['hits']
              and type(e['new_flights']) is int
              and e['new_flights']==2*(plan.FIT+plan.HOLD+n)+plan.FIT*int(collector!=retained)+extra,
              'invalid admission or flight count')
        if hybrid:
            rejected=0 if accepted_now else rejected+1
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


def _return_report(history,lines):
    rows=[]
    for event in history:
        rec=event['returns']
        parent=event['lineage']
        challenge=event.get('challenge')
        fresh=bool(challenge and challenge['chosen']=='fresh')
        # Report the weights actually sent to the screen, even if the fit check vetoed both.
        updates=challenge['updates'] if fresh else rec['updates']
        heads={head+'_changed':updates[head].get('changed') for head in ('plan','correction')}
        if 'screen' in event:
            screen=event['screen']
            heads.update(imitation=screen['imitation'],proposal=screen['proposal'],
                         proposal_source='fresh' if fresh else 'protected',
                         fit_choice=challenge['chosen'] if challenge else 'not_run',
                         fit_check_flights=challenge['flights'] if challenge else 0,
                         screen_passed=screen['passed'],screen_flights=screen['flights'],
                         screen_choice=screen['choice'])
            for head in ('plan','correction'):
                heads[head+'_proposed']=heads[head+'_changed']
                heads[head+'_changed']=heads[head+'_proposed'] and screen['passed']
        for head,update in updates.items():
            for name,val in update.get('fit_probes',{}).items():
                heads[head+'_'+name]=val
        rows.append(dict(round=event['generation'],ledger_parent=parent['ledger_parent'],
                         collector=parent['collector'],weights_from=parent['weights_from'],
                         rollback=parent['rollback'],rejected_before=parent['rejected_before'],
                         candidate=event['candidate'],accepted=event['gate']['accepted'],
                         flights=rec['flights'],**{k:rec['summary'][k] for k in RETURN_COUNTS},
                         evidence=rec['evidence'],**heads,updates=report._json(updates).decode('utf8')))
    rolled='、'.join(str(r['round']) for r in rows if r['rollback']) or '无'
    totals={k:sum(r[k] for r in rows) for k in RETURN_COUNTS}
    lines.extend(['','## 反事实回报学习','',
                  f"连续 {return_lineage.REJECT_LIMIT} 次拒绝后，下一轮改用保留模型采集状态并初始化两个网络头，保留历史数据。回退轮次为 {rolled}。",
                  f"本阶段反事实计算共 {sum(r['flights'] for r in rows)} 架次。新任务基准重放 {totals['references']} 次，候选飞行 {totals['branches']} 次，跳过 {totals['skipped']} 次候选请求。",
                  f"正优势 {totals['positive']} 条，负优势 {totals['negative']} 条，零优势 {totals['zero']} 条，满足训练条件 {totals['trainable']} 条。",
                  f"有 {totals['rescued']} 个原失败任务至少有一个候选命中，有 {totals['lost']} 个原成功任务至少有一个候选未命中。每个任务仅计一次。",
                  'return_learning.csv 逐轮列出采集模型、回退、分支、更新和证据摘要。',
                  '跨档次数按训练集的相同观测，比较模仿学习后与回报更新后的当期变构请求。实际构型仍由认证执行链确定。',
                  '训练分支的回报差不能替代独立采纳评价或冻结策略的全域评价。'])
    for key,label in [('plan_changed','初始计划头'),('correction_changed','后续修正头')]:
        if all(type(row.get(key)) is bool for row in rows):
            if 'screen_passed' in rows[0]:
                proposed=sum(row[key.replace('_changed','_proposed')] for row in rows)
                lines.append(f"{label}提出权重更新 {proposed} 轮，筛查后保留 {sum(row[key] for row in rows)} 轮，"
                             f"其中通过采纳 {sum(row[key] and row['accepted'] for row in rows)} 轮。")
            else:
                lines.append(f"{label}实际接受回报更新 {sum(row[key] for row in rows)} 轮，其中候选策略通过采纳 {sum(row[key] and row['accepted'] for row in rows)} 轮。")
    if 'screen_passed' in rows[0]:
        lines.append("return_learning.csv 中 proposed 表示筛查前的权重变化，changed 表示筛查后保留的变化。"
                     "跨档次数与 updates 均按实际送入筛查的提案计算。"
                     "fit_choice 记录拟合任务复飞的预选结果，若两者均被否决，保护提案只作筛查对比。")
    return report._csv(rows)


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
    files={'cases.csv':report._csv(cases),'results.csv':report._csv(results),
           'generations.csv':report._csv(rounds),
           'training_tiles.csv':report._csv(tiles),
           'coverage.csv':report._csv([row for e in history for row in e['coverage']])}
    if frozen.get('hybrid'):
        files['return_learning.csv']=_return_report(history,lines)
    files['report_zh.md']=('\n'.join(lines)+'\n').encode('utf8')
    return files
