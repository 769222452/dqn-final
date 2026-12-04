"""Report all seeds and all held-out cases without additional comparison flights."""
from pathlib import Path
import argparse
import csv
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from experiments.conference_300s_delta2089.common import write_json,sha256

def load(p):return json.loads(Path(p).read_text())

def main():
    p=argparse.ArgumentParser()
    for k in ('out','protocol','scenarios'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();out=a.out;dest=out/'report';dest.mkdir(exist_ok=True)
    gen=load(out/'GENERALIZATION.json');frozen=load(out/'FROZEN.json');rows=[];train=[]
    for item in frozen['policies']:
        s=item['seed'];st=load(out/'train'/f'morph_s{s}'/'state.json');done=load(out/'train'/f'morph_s{s}'/'TRAIN_COMPLETE.json')
        cases=[r for r in gen['cases'] if r['seed']==s];nom=next(r for r in cases if r['scenario']['scenario_id']=='nominal')
        tests=[r for r in cases if r['scenario']['scenario_id']!='nominal']
        train.append(dict(seed=s,iterations=st['iteration'],accepted=done['accepted_iterations'],reason=done['reason'],
            nominal_range_km=nom['range_km'],nominal_completed=nom['completed'],nominal_morph_changes=nom['geometry_changes'],
            nominal_gain_over_training_initial_m=1000*(nom['range_km']-st['initial_range_km']),
            heldout_completed=sum(r['completed'] for r in tests),heldout_count=len(tests),
            heldout_mean_recorded_range_km=float(np.mean([r['range_km'] for r in tests])),
            physical_violation_records=sum(r['physical_violation_records'] for r in cases),
            training_iteration_wall_s=sum(r['wall_s']['total'] for r in st['history'])))
        for r in cases:
            rows.append(dict(seed=s,scenario=r['scenario']['scenario_id'],offset_h_m=r['scenario']['offset_h_m'],
                offset_V_mps=r['scenario']['offset_V_mps'],completed=r['completed'],category=r['category'],
                stop=r['stop'],range_km=r['range_km'],t_end_s=r['t_end_s'],G=r['G'],
                geometry_changes=r['geometry_changes'],physical_violation_records=r['physical_violation_records'],
                wall_s=r['job_wall_s']))
    for name,data in [('training_summary',train),('all_evaluation_cases',rows)]:
        with (dest/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    stages={p.parent.name:load(p) for p in (out/'stages').glob('*/state.json')}
    summary=dict(protocol_sha256=sha256(a.protocol),frozen_sha256=sha256(out/'FROZEN.json'),
        candidate_count=2089,excluded=['F8D_01351','F8D_00081'],training=train,evaluation=rows,stages=stages,
        comparisons='No fixed geometry or absolute-CL training/evaluation arms were run.',
        interpretation='Initial-to-final improvement uses the required initial parent policy within this training; held-out failures included.')
    write_json(dest/'REPORT_SUMMARY.json',summary)
    lines=['# 2089构型增量CL实验结果','',
      '独立300 s最大航程任务；排除F8D_01351与F8D_00081，初始构型F8D_01412。',
      '保留19个CL档位，动作是上一请求档位的−2/−1/0/+1/+2档增量，每12 s决策。',
      '使用完整认证执行链、8 s变构、30 s前视、独立审计和真实OCP接管。',
      '反事实动作保持一个周期，之后父策略根据新物理状态和CL累积状态闭环续飞。',
      '仅变构组7个种子；全部冻结后，每种子名义初态及40个留出初态，共287条评价。',
      '未新增固定构型或绝对CL对照，故不能据此单独归因增量参数化或删除构型的贡献。','',
      '|种子|轮数|采纳|名义航程/km|相对训练起点增量/m|变构次数|留出完成|真实越限记录|停止原因|',
      '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in train:
        lines.append(f"|{r['seed']}|{r['iterations']}|{r['accepted']}|{r['nominal_range_km']:.6f}|{r['nominal_gain_over_training_initial_m']:.3f}|{r['nominal_morph_changes']}|{r['heldout_completed']}/40|{r['physical_violation_records']}|{r['reason']}|")
    failures=[r for r in rows if not r['completed']]
    lines+=['','全部失败案例：',json.dumps(failures,ensure_ascii=False,indent=2) if failures else '无。',
            '', '各阶段时间和逐案例轨迹路径见REPORT_SUMMARY.json与运行目录。物理失败与工程失败分别保留。',
            '代理教师上下文来自旧开发轨迹前300 s物理状态；被剔除构型按固定等CL最小阻力规则替换，所有OCP目标重新求解。']
    (dest/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    axs[0].bar([str(r['seed']) for r in train],[r['nominal_range_km'] for r in train],color='#28659A')
    axs[0].set(xlabel='Training seed',ylabel='Nominal range / km')
    for j,r in enumerate(train):
        vals=[x['range_km'] for x in rows if x['seed']==r['seed'] and x['scenario']!='nominal']
        axs[1].scatter(np.full(len(vals),j),vals,s=12,color='#278E8F',alpha=.65)
    axs[1].set(xticks=range(len(train)),xticklabels=[str(r['seed']) for r in train],xlabel='Training seed',ylabel='Held-out recorded range / km')
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(dest/('range_results.'+ext),dpi=240)
    print('\n'.join(lines),flush=True)

if __name__=='__main__':main()
