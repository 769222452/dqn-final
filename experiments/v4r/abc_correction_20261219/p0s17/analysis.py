"""Report eligibility and observed action changes. Never influence the training or cohort selection."""
from .recheck import *
from .post import csv_out,LABEL
import csv
def progress():
    key=meta()
    base=receipt('baseline')['base']
    scores=[];epochs=[];probes=[];events=[];ops=[]
    savable=set()
    cum=[]
    for i in range(5):
        tag='train'+str(i) if i else 'baseline'
        if not (ROOT/'review'/(tag+'_verified.json')).exists():break
        snapshot=load(ROOT/'review'/(tag+'_verified.json'))
        check(snapshot['protocol']==key,'analysis identity')
        full=snapshot['rows']
        pop,all_rec,parents,_=recover(i)
        chosen={k:all_rec[parents[r['context']]][k] for k,r in base.items()}
        if i:
            probes.extend(full)
            savable.update(x['seed'] for x in full if x['net']==1)
        s=score(chosen,ids('fit'))
        row=dict(round=i,hit=s['hits'],mean_G=s['G'],gains=sum(not base[k]['hit']and r['hit']for k,r in chosen.items()),
                 losses=sum(base[k]['hit']and not r['hit']for k,r in chosen.items()),failed=len(s['fail']),
                 physical=len(s['violations']),cum_recoverable=len(savable),choices=' '.join(parents))
        if i:check(s==load(ROOT/f'round{i}.json')['history']['fit'],'score drift')
        epochs.append(row)
        for m in sorted({r['role']for r in full}):
            subgroup=[r for r in full if r['role']==m]
            events.extend(r for r in subgroup if not r['category'].startswith('COMPLETED_'))
            scores.append(dict(role=m,round=i,hits=sum(r['hit'] for r in subgroup),mean_G=mean(r['G'] for r in subgroup),
                gained=sum(r['net']==1 for r in subgroup),lost=sum(r['net']==-1 for r in subgroup),
                initial_w=sum(r['initial_changed']for r in subgroup),middle_w=sum(r['middle_changed']for r in subgroup),
                any_w=sum(r['any_w']for r in subgroup),geo=sum(r['changed_geo']for r in subgroup),
                lift=sum(r['changed_lift']for r in subgroup),state=sum(r['changed_state']for r in subgroup)))
        for g,sel in enumerate(parents):
            ks=[k for k,r in base.items()if r['context']==g]
            ops.append(dict(round=i,group=g,selected=sel,n=len(ks),previous_hits=sum(base[k]['hit']for k in ks),
                            new_hits=sum(chosen[k]['hit']for k in ks),mean_G=score(chosen,ks)['G']))
        print(tag, row['choices'],row['hit'],round(row['mean_G'],5),'gains',row['gains'],'losses',row['losses'],'upper union',row['cum_recoverable'])
    return dict(epochs=epochs,policies=scores,contexts=ops,probes=probes,events=events)
def analyze():
    h=progress()
    check(len(h['epochs'])==5 and len(h['probes'])==1920,'unfinished')
    for name,table in [('训练轮次','epochs'),('候选策略','policies'),('分组更新','contexts'),('搜索1920次','probes')]:
        csv_out(name,h[table])
    totals=load(ROOT/'review/统计.json');records=load(ROOT/'review/final_verified.json')['rows']
    verified=h['probes']+load(ROOT/'review/baseline_verified.json')['rows']+records
    check(len(verified)==2803 and len({(r['role'],r['seed'])for r in verified})==2803,'duplicate')
    all_failures=[]
    for r in verified:
        if r['category'].startswith('COMPLETED_'):continue
        v=read(r['role'],r['seed'])['row']
        all_failures.append(dict(role=r['role'],seed=r['seed'],split=CASES[r['seed']]['split'],category=r['category'],
                                 t=v['t_end'],reason=v['reason'],constraints=' '.join(v['violated_constraints']or []),G=r['G']))
    if all_failures:csv_out('所有中断记录',all_failures)
    stage=[a for a in records if a['role']=='final']
    stats=[]
    for sp in ['fit','hold','dev']:
        for g in range(NG):
            group=[a for a in stage if a['seed']in ids(sp) and a['context']==g]
            stats.append(dict(split=sp,bucket=g,n=len(group),role=load(ROOT/'round4.json')['selected'][g],
                       previous_hits=sum(r['hit']-r['net']for r in group),hit=sum(r['hit']for r in group),
                       gained=sum(r['net']==1 for r in group),lost=sum(r['net']==-1 for r in group),
                       w0_diff=sum(r['initial_changed']for r in group),w_any_diff=sum(r['any_w']for r in group),
                       geometry_diff=sum(r['changed_geo']for r in group),state_diff=sum(r['changed_state']for r in group)))
    csv_out('选中策略的跨组表现',stats)
    cc=load(ROOT/'complete.json')
    pairs=totals['panels']
    passed=all(pairs[s]['pairs']['final-base']['gate'] for s in ('hold','dev'))
    n=pairs['dev']['methods']['final']['hit']
    sub=Counter(a['category'] for a in h['probes'])
    summary_tot=dict(n=n,above90=bool(n>108),gate=passed,all=dict(Counter(a['category'] for a in verified)),
            probes=dict(sub),total=cc,parameters=[r for r in h['contexts']if r['round']==4],final_contexts=stats)
    save(ROOT/'review/验收.json',summary_tot)
    msg=['# Center17 联合策略单种子记录','',
       f"开发集 {n}/120（{n/1.2:.2f}%），{'已严格超过' if n>108 else '未严格超过'} 90%。按本次事先设定的命中、回报与安全条件，{'通过' if passed else '未通过'}内部与开发两组联合筛选。原 ARS 权重保留，本轮无自动部署。",'',
       f"作业 {JOB}，{cc['workers']} 个工作进程，作业内训练与评估耗时 {cc['elapsed']/60:.2f} 分钟。云端程序正常结束。冻结后 120 例训练重放与选中原始飞行逐步一致，另外 3 例重新加载检查通过。",'',
       '## 训练中的策略选择','',
       '|轮次|训练命中|平均 G|救回|损失|已测候选曾命中的原失败数|','|---|---:|---:|---:|---:|---:|']
    for r in h['epochs']:
        msg.append(f"|{r['round']}|{r['hit']}/120|{r['mean_G']:.4f}|{r['gains']}|{r['losses']}|{r['cum_recoverable']}|")
    msg.extend(['','第 0 轮为本次复飞的原 ARS。最后一列按训练目标事后去重，取历轮所有候选的成功并集，只反映搜索覆盖。不同轮和候选重复使用训练任务，不能用 1920 当作独立样本数。','',
        f"16 个完整候选共 1920 架次，其中 {sum(r['any_w']for r in h['probes'])} 次实际改变至少一个离散阻力请求，{sum(r['changed_geo']for r in h['probes'])} 次改变源或目标构型，{sum(r['changed_state']for r in h['probes'])} 次改变飞行状态序列。较同场景基线有 {sum(r['net']==1 for r in h['probes'])} 次由失败转命中，{sum(r['net']==-1 for r in h['probes'])} 次由命中转失败。",'',
        '## 开发集中各分组的迁移效果','',
        '|开局原网络 w 分组|参数来源|分母|原命中|新命中|救回|损失|实际换档请求有变化|构型序列有变化|','|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    names=['[0, 0.10]','(0.10, 0.17]','(0.17, 0.30]','(0.30, 0.45]','(0.45, 1]']
    for r in stats:
        if r['split']=='dev':msg.append('|'+names[r['bucket']]+'|'+'|'.join(str(r[x])for x in ('role','n','previous_hits','hit','gained','lost','w_any_diff','geometry_diff'))+'|')
    msg+=['','base 表示该组保留原 ARS。gXXcN 表示第 XX 轮第 N 个候选在这一组的参数。每次飞行由初始网络给出的连续 w 唯一决定分组，后续按每次观测重新计算反馈。', '',
          '## 训练和评价的失败记录','',
          '全体飞行计数含基线、训练、复飞验证和消融，均不合并计算成功率。完整分母及配对区间见《配对复核》。','']
    for k,v in summary_tot['all'].items():msg.append(f"- {k} 共 {v} 次，含搜索候选 {sub[k]} 次。")
    c.atom(ROOT/'review/训练与验收.md',('\n'.join(msg)+'\n').encode('utf-8'))
    print('above90',n>108,'gate',passed,summary_tot['all'])
if __name__=='__main__':
    if 'progress' in sys.argv:progress()
    else:analyze()
