"""Read-only extraction of already recorded plan-flight evidence.

No project module is imported and no plant/controller/solver is run. Formal
representatives are fixed beforehand: acceptance case 0, start_rule and
fixed_G_s0/ridge_G_s0/mlp_G_s0. An engineering benchmark is only a parser check.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import yaml

DEFAULT_REPO=Path(r'E:\work\target-rl-plan-20261201')
DEFAULT_OPS=Path(r'E:\work\plan_operations_20261201')
REL_ROOT=Path('runs/v4p_plan_20261201/F8D2000B/plan')
REPRESENTATIVES=('start_rule','fixed_G_s0','ridge_G_s0','mlp_G_s0')
LABELS={'start_rule':'起点规则','fixed_G_s0':'固定计划','ridge_G_s0':'岭回归计划选择器','mlp_G_s0':'五网络集成计划选择器',
        'engineering_base':'工程飞行检查（非正式采纳场景）'}
COLORS={'start_rule':'#747D87','fixed_G_s0':'#B1884B','ridge_G_s0':'#3D708F','mlp_G_s0':'#A65767','engineering_base':'#3D708F'}
NAMES=('h_m','V_mps','gamma_rad','range_m','q_pa','heat_wm2','load_g','Mach',
       'CL_force_nominal_density','CD_force_nominal_density','drag_N','lift_N')
MARGINS=('altitude_lower','altitude_upper','velocity_lower','velocity_upper','gamma_lower','gamma_upper',
         'dynamic_pressure','heat_flux','load_factor','mach_lower','mach_upper')


def canonical(v):
    return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def digest(v):
    return hashlib.sha256(canonical(v)).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def write_csv(path,rows):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def finite(x,key):
    value=float(x)
    if not math.isfinite(value):
        raise ValueError(f'Nonfinite executed quantity {key}: {x!r}')
    return value


def extract(path,cfg):
    """Initial k1 sample + each true RK end sample, preserving interval convention.

    The sample at a command boundary is the end of the preceding interval;
    decision-level right-continuous commands are exported separately.
    """
    path=Path(path)
    if not path.is_file():raise FileNotFoundError(path)
    Sref=float(cfg['vehicle']['reference_area_m2'])
    duration=float(cfg['execution']['morph']['transition_s'])
    header=outcome=None
    samples=[];decisions=[];plans=[];events=[];certificates=[]
    expected_t=None
    s0=None
    geometry_restarts=0
    noncommitted=0
    for line in gzip.open(path,'rt',encoding='utf-8'):
        record=json.loads(line)
        kind=record.get('kind')
        if kind=='header':
            if header is not None:raise ValueError('Repeated flight header')
            header=record
            if record.get('schema')!='plan-flight-evidence/1':raise ValueError('Unknown evidence schema')
            if tuple(record.get('sample_names',[]))!=NAMES:raise ValueError('Changed sample row order')
            initial=record['initial_state']['attributes']
            s0=float(initial['s0']); expected_t=float(initial['t'])
            continue
        if kind=='plan_choice':
            plans.append(record);continue
        if kind=='outcome':
            if outcome is not None:raise ValueError('Multiple outcome records')
            outcome=record;continue
        if kind!='decision':continue
        if header is None:raise ValueError('Decision before header')
        before=record['before'];ex=record.get('execution');t0=float(before['t'])
        d={'t_start_s':t0,'t_end_s':float(record['t_end']),'committed':bool(ex),'status_reason':record.get('status_reason'),
           'CL_policy_request':before['CL_target'],'w_policy_request':before['requested_w'],
           'certificate_attempts':len(record.get('certificates',[])),
           'certificate_passes':sum(p.get('status')=='VERIFIED_PASS' for p in record.get('certificates',[])),
           'oracle_attempts':len(record.get('oracle_events',[])),
           'oracle_accepted':sum(bool(e.get('accepted')) for e in record.get('oracle_events',[])),
           'decision_wall_s':record.get('wall_s')}
        for p in record.get('certificates',[]):
            certificates.append({'decision_t_s':t0,'status':p.get('status'),'action':p.get('action'),
                                 'failure':p.get('failure'),'certificate_id':p.get('certificate_id',p.get('id'))})
        for e in record.get('oracle_events',[]):events.append({'decision_t_s':t0,'kind':'oracle',**e})
        for e in record.get('physics_events',[]):events.append({'decision_t_s':t0,'kind':'physical_fallback',**e})
        if not ex:
            noncommitted+=1;decisions.append(d);continue
        info=ex['info'];roll=ex['truth_rollout'];post=info['post_context']
        if not roll.get('truth'):raise ValueError('Cannot extract nominal prediction as flown evidence')
        smp=np.asarray(roll['samples'],float)
        dt=float(roll['dt']);local=np.asarray(roll['times'],float);alpha=np.asarray(roll['alpha'],float)
        n=len(local)
        if smp.shape!=(12,5*n) or len(alpha)!=n or not np.isfinite(smp).all():
            raise ValueError(f'Invalid truth samples at t={t0}')
        if abs(dt-.5)>1e-12 or not np.allclose(local,np.arange(n)*dt,atol=1e-12,rtol=0):
            raise ValueError('Unexpected execution integration grid')
        if abs(expected_t-t0)>1e-8:raise ValueError(f'Flight time gap {expected_t} -> {t0}')
        if abs(t0+n*dt-float(record['t_end']))>1e-8:raise ValueError('Recorded end time disagrees with sample count')
        source=str(info['source_geometry']);target=str(info['target_geometry'])
        rate=float(post['rate']);frac0=float(post['fraction'])
        if abs(float(info['fraction_start'])-frac0)>1e-12:raise ValueError('Transition start fraction differs')
        if source!=target and rate not in (0.,1./duration):raise ValueError('Unexpected frozen transition rate')
        geometry_restarts+=int(bool(info.get('transition_started')))
        d.update(CL_certified_command=float(info['CL_cmd']),source_geometry=source,target_geometry=target,
                 transition_started=bool(info.get('transition_started')),transition_command_locked=bool(info.get('transition_locked')),
                 transition_start_s=float(info['transition_start_s']),fraction_start=float(info['fraction_start']),
                 fraction_end=float(info['fraction_end']),execution_channel=info.get('channel'),
                 executed_CL_force_mean=info.get('executed_CL_mean'),
                 execution_audit_min_margin=info.get('execution_audit_min_margin'),
                 actual_min_margin=roll.get('min_margin'))
        for name,value in zip(MARGINS,roll['margins']):d['actual_interval_margin_'+name]=float(value)
        decisions.append(d)
        indices=([(0,t0,0,'initial_right_limit')] if not samples else [])+[
            (5*j+4,t0+local[j]+dt,j,'interval_end_left_limit') for j in range(n)]
        for idx,ti,j,convention in indices:
            vals={name:float(smp[k,idx]) for k,name in enumerate(NAMES)}
            q=finite(vals['q_pa'],'q_pa')
            if q<=0:raise ValueError('Cannot normalize force with nonpositive actual q')
            frac=1. if source==target else min(1.,max(0.,frac0+rate*(ti-t0)))
            if idx==5*n-1 and abs(frac-float(info['fraction_end']))>1e-9:
                raise ValueError('Recorded transition progress disagrees with frozen 8-second blend')
            vals.update(t_s=float(ti),range_relative_km=(vals['range_m']-s0)/1000,
                        gamma_deg=math.degrees(vals['gamma_rad']),alpha_rad=float(alpha[j]),
                        alpha_deg=math.degrees(float(alpha[j])),CL_actual=vals['lift_N']/(q*Sref),
                        CD_actual=vals['drag_N']/(q*Sref),CL_policy_request=float(before['CL_target']),
                        CL_certified_command=float(info['CL_cmd']),w_policy_request=float(before['requested_w']),
                        source_geometry=source,target_geometry=target,source_index=int(post['source']),target_index=int(post['target']),
                        blend_fraction=frac,transition_active=bool(source!=target and frac<1.-1e-10),
                        transition_command_locked=bool(info.get('transition_locked')),
                        transition_start_s=float(info['transition_start_s']),
                        settled_geometry_id=target if frac>=1.-1e-10 else (source if frac<=1e-10 else None),
                        interval_start_s=t0,execution_channel=info.get('channel'),sample_convention=convention)
            samples.append(vals)
        expected_t=t0+n*dt
    if header is None or outcome is None:raise ValueError('Incomplete gzip evidence: missing header/outcome')
    if samples:
        if abs(samples[-1]['t_s']-float(outcome['t_end']))>1e-8:raise ValueError('Trajectory end differs from outcome')
        if not np.allclose([samples[-1]['range_relative_km'],samples[-1]['V_mps'],samples[-1]['h_m']],
                           [outcome['range_km'],outcome['V_end'],outcome['h_end']],rtol=0,atol=1e-9):
            raise ValueError('Extracted final state disagrees with recorded outcome')
        differences=np.diff([s['t_s'] for s in samples])
        if not np.allclose(differences,.5,rtol=0,atol=1e-9):raise ValueError('Duplicate or missing half-second samples')
    if geometry_restarts!=int(outcome['n_switches']):raise ValueError('Morph command count differs from recorded outcome')
    # An engineering benchmark can explicitly declare its one held plan in its
    # header. This does not fabricate unavailable online plan-choice records.
    if not plans and 'base_plan' in header.get('metadata',{}):
        plans=[{'kind':'plan_choice','t':header['initial_state']['attributes']['t'],
                'plan':header['metadata']['base_plan'],'source':'engineering_header_held_base'}]
    return {'header':header,'outcome':outcome,'samples':samples,'decisions':decisions,'plans':plans,'events':events,
            'certificates':certificates,'input_sha256':sha(path),'input_path':str(path),
            'checks':{'source_is_truth':True,'half_second_endpoints':len(samples),
                      'committed_decisions':sum(d['committed'] for d in decisions),
                      'uncommitted_attempts':noncommitted,'transition_events':geometry_restarts,
                      'final_state_matches_outcome':True,'CL_definition':'lift_N / (actual_q_Pa * S_ref_m2)',
                      'CD_definition':'drag_N / (actual_q_Pa * S_ref_m2)','S_ref_m2':Sref,
                      'raw_density_scaled_CL_CD_preserved':True,'raw_interval_constraint_margins_preserved':True}}


def plotting_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    found={x.name for x in font_manager.fontManager.ttflist}
    font=next((f for f in ('Microsoft YaHei','Microsoft YaHei UI','SimHei','Noto Sans CJK SC') if f in found),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.unicode_minus':False,'axes.linewidth':.7,'axes.labelcolor':'#273545',
                         'xtick.color':'#465362','ytick.color':'#465362','figure.facecolor':'white',
                         'axes.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})
    return plt,font


def savefig(fig,folder,name):
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/(name+'.png'),bbox_inches='tight')
    fig.savefig(folder/(name+'.pdf'),bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None})


def plot_all(records,cfg,out):
    plt,font=plotting_setup();folder=out/'figures';names=[]
    fig,axes=plt.subplots(2,2,figsize=(9.6,6.2),sharex=True,constrained_layout=True)
    specs=[('h_m',.001,'高度 / km'),('V_mps',.001,'速度 / (km/s)'),
           ('range_relative_km',1,'累计航程 / km'),('gamma_deg',1,'航迹角 / (°)')]
    for name,record in records.items():
        t=[r['t_s'] for r in record['samples']]
        for ax,(key,scale,label) in zip(axes.ravel(),specs):
            ax.plot(t,[r[key]*scale for r in record['samples']],color=COLORS[name],lw=1.45,label=LABELS[name])
            ax.set_ylabel(label);ax.grid(axis='y',alpha=.17)
        for ax in axes[-1]:ax.set_xlabel('飞行时间 / s')
    axes[0,0].legend(frameon=False,fontsize=8,loc='best')
    savefig(fig,folder,'trajectory_comparison');plt.close(fig);names.append('trajectory_comparison')
    fig,axes=plt.subplots(3,1,figsize=(9.2,7.0),sharex=True,constrained_layout=True)
    limits=cfg['mission']['limits']
    constraints=[('q_pa',1e-3,'动压 / kPa',limits['dynamic_pressure_pa_max']),
                 ('heat_wm2',1e-6,'热流代理 / (MW/m²)',limits['heat_proxy_wm2_max']),
                 ('load_g',1,'过载 / g',limits['load_factor_g_max'])]
    for name,record in records.items():
        t=[r['t_s'] for r in record['samples']]
        for ax,(key,scale,label,limit) in zip(axes,constraints):
            ax.plot(t,[r[key]*scale for r in record['samples']],lw=1.4,color=COLORS[name],label=LABELS[name])
    for ax,(key,scale,label,limit) in zip(axes,constraints):
        ax.axhline(limit*scale,color='#964B4B',lw=1.,ls=(0,(4,3)),label='约束上限')
        ax.set_ylabel(label);ax.grid(axis='y',alpha=.17);ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False,fontsize=8,ncol=2,loc='best');axes[-1].set_xlabel('飞行时间 / s')
    savefig(fig,folder,'safety_comparison');plt.close(fig);names.append('safety_comparison')
    for name,record in records.items():
        s=record['samples'];d=[x for x in record['decisions'] if x['committed']];p=record['plans']
        fig,axes=plt.subplots(3,1,figsize=(9.2,6.8),sharex=True,constrained_layout=True,gridspec_kw={'height_ratios':[2.,1.4,.7]})
        if s:
            t=np.asarray([r['t_s'] for r in s]);td=[r['t_start_s'] for r in d]+[t[-1]]
            def held(key):return [r[key] for r in d]+[d[-1][key]]
            axes[0].plot(t,[r['CL_actual'] for r in s],color='#AD5361',lw=1.1,label='实际升力系数')
            axes[0].step(td,held('CL_policy_request'),where='post',color='#466D9C',lw=1.2,label='策略 CL 目标')
            axes[0].step(td,held('CL_certified_command'),where='post',color='#2B8A8F',lw=1.,ls='--',label='认证后 CL 指令')
            axes[1].step(td,held('w_policy_request'),where='post',color='#466D9C',lw=1.3,label='请求变构档位 w')
            axes[1].plot(t,[r['blend_fraction'] if r['source_geometry']!=r['target_geometry'] else np.nan for r in s],
                         color='#AD5361',lw=.9,label='正在过渡时的进度 λ')
            for e in d:
                if e['transition_started']:
                    for ax in axes[:2]:ax.axvspan(e['t_start_s'],min(t[-1],e['t_start_s']+8.),color='#E4EAF0',alpha=.45,zorder=0)
            if p:
                axes[2].step([float(r['t']) for r in p]+[t[-1]],[r['plan'] for r in p]+[p[-1]['plan']],
                             where='post',color=COLORS[name],lw=1.7)
                ids=sorted({int(r['plan']) for r in p})
                axes[2].set_yticks(ids,[f'P{i}' for i in ids])
        axes[0].set_ylabel('升力系数');axes[1].set_ylabel('档位 / 过渡进度');axes[2].set_ylabel('高层计划')
        axes[1].set_ylim(-.04,1.04)
        for ax in axes:ax.grid(axis='y',alpha=.17)
        axes[0].legend(frameon=False,fontsize=8,ncol=3);axes[1].legend(frameon=False,fontsize=8,ncol=2)
        axes[2].set_xlabel('飞行时间 / s')
        savefig(fig,folder,'controls_'+name);plt.close(fig);names.append('controls_'+name)
    return {'names':names,'font':font}


def formal_records(root):
    manifest=read(root/'identity.json')
    if digest({k:v for k,v in manifest.items() if k!='id'})!=manifest['id']:raise ValueError('Manifest changed')
    index=read(root/'deployment_index.json')
    if index['identity']!=manifest['id']:raise ValueError('Deployment index identity mismatch')
    entries={e['name']:e for e in index['selectors']}
    if not all(n in entries for n in REPRESENTATIVES):raise ValueError('Missing predefined representative selectors')
    ncase=len(manifest['acceptance_cases']);canonical={e['canonical_name'] for e in entries.values()}
    if read(root/'learning/learning_state.json')['status']!='COMPLETED':raise ValueError('Fitting not completed')
    # No incomplete formal batch is silently presented as the final comparison.
    rows={}
    for policy in sorted(canonical):
        for case in range(ncase):
            key={'policy':policy,'case':case}
            path=root/'store/results/deployment'/(digest(key)+'.json')
            item=read(path)
            if (item['identity']!=manifest['id'] or item['key']!=key or
                item['dependency_identity']!=entries[policy]['dependency_identity'] or
                item['result_sha256']!=digest(item['result'])):raise ValueError(f'Deployment record mismatch: {path}')
            if item['result']['failure_category']=='INCOMPLETE':raise ValueError('Nonterminal deployment outcome')
            rows[(policy,case)]=item['result']
    selected={}
    for name in REPRESENTATIVES:
        e=entries[name];r=rows[(e['canonical_name'],0)]
        if sha(r['evidence_path'])!=r['evidence_sha256']:raise ValueError('Raw evidence changed')
        selected[name]=(r,e)
    return manifest,selected


def build_output(records,cfg,out,provenance):
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'Refusing to overwrite prior derived files: {out}')
    out.mkdir(parents=True,exist_ok=True)
    for name,r in records.items():
        folder=out/name
        write_csv(folder/'trajectory_0p5s.csv',r['samples'])
        write_csv(folder/'decisions_3s.csv',r['decisions'])
        write_csv(folder/'plan_choices.csv',r['plans'])
        write_csv(folder/'certification_attempts.csv',r['certificates'])
        write_csv(folder/'takeover_events.csv',r['events'])
        write_csv(folder/'morph_commands.csv',[d for d in r['decisions'] if d.get('transition_started')])
        write_json(folder/'outcome.json',r['outcome'])
        write_json(folder/'extraction_checks.json',r['checks'])
    figures=plot_all(records,cfg,out)
    metadata={'schema':'plan-derived-trajectory/1','created_utc':datetime.now(timezone.utc).isoformat(),**provenance,
              'extractor_path':str(Path(__file__).resolve()),'extractor_sha256':sha(__file__),
              'python':sys.version,'numpy':np.__version__,
              'sample_rule':'initial k1 sample, then RK end columns 4,9,...,29 per 3-second execution; dt=0.5 s',
              'boundary_rule':'A boundary row is the preceding interval endpoint (left-limit control). Separate decision CSV stores new right-limit command.',
              'coefficient_definition':{'CL_actual':'lift_N / (q_pa * S_ref_m2)','CD_actual':'drag_N / (q_pa * S_ref_m2)',
                                       'S_ref_m2':cfg['vehicle']['reference_area_m2'],
                                       'raw_CL_CD':'CL_force_nominal_density / CD_force_nominal_density retain original density-scaled values'},
              'geometry_definition':'Source/target IDs and lambda identify the linear coefficient blend. Geometry indices are categorical, never interpolated into a new index.',
              'constraint_rule':'Original per-decision all-RK minimum margins are preserved. Half-second plotted endpoints alone are not the safety audit.',
              'inputs':{n:{'path':r['input_path'],'sha256':r['input_sha256'],'scenario':r['header']['initial_state']['scenario'],
                           'target':r['header']['initial_state']['target'],'checks':r['checks']} for n,r in records.items()},
              'figures':figures}
    write_json(out/'DERIVATION_MANIFEST.json',metadata)
    note=['# 代表性飞行轨迹：原始证据的只读提取','',
          '## 数据身份','',
          '用途：'+('工程飞行解析检查；不是正式独立采纳场景结果。' if provenance['mode']=='engineering_benchmark' else
                   '正式独立采纳场景 0；在看到结果前固定该场景和四种方法，不按好坏挑选。'),'',
          '只读取既有 gzip 证据，未运行飞行、OCP、快速预测或额外物理积分。', '',
          '## 列与口径','',
          '- `trajectory_0p5s.csv`：首点和每个 0.5 s RK 步末端。高度、速度、航程、航迹角、Mach、动压、热流、过载、攻角及真实升阻力。',
          '- `CL_actual = L/(q_actual S_ref)`，`CD_actual = D/(q_actual S_ref)`。原始包含密度倍数的 CL/CD 另列保留。',
          '- `decisions_3s.csv`：策略 CL 目标、认证后 CL 指令、请求档位 w、认证/接管次数和原始整段 RK 约束裕度。',
          '- `source_geometry`、`target_geometry`、`blend_fraction` 表示实际执行构型对和 8 s 进度；不把构型编号当成连续物理量。',
          '- `transition_command_locked` 是当前 3 s 周期的新指令锁定标记；`transition_active` 是该 0.5 s 样本时刻是否仍在过渡。',
          '- 0.5 s 采样图不能代替 0.1 s 独立名义审计或全部 RK 样本的真值约束检查；原始证据均保留。',
          '- 边界样本保留上一段末端控制，右侧新命令单独保存在 3 s 决策表。',
          '- 灰色窄带标记发起变构后的 8 s 区间；控制图中的 w 和 λ 是不同量。', '',
          '## 图与完整性','']
    note += [f'- `{n}`：{len(r["samples"])} 个样本、{r["checks"]["committed_decisions"]} 次实际执行、'
             f'{r["checks"]["transition_events"]} 次变构；终止 `{r["outcome"]["failure_category"]}`。' for n,r in records.items()]
    note+=['','所有输入哈希、源代码哈希、方法别名及单位定义见 DERIVATION_MANIFEST.json。','']
    (out/'README_ZH.md').write_text('\n'.join(note),encoding='utf-8')
    sums=[f'{sha(p)}  {p.relative_to(out).as_posix()}' for p in sorted(out.rglob('*')) if p.is_file() and p.name!='SHA256SUMS']
    (out/'SHA256SUMS').write_text('\n'.join(sums)+'\n',encoding='utf-8')
    return {'out':str(out),'files':len(sums),'method_checks':{n:r['checks'] for n,r in records.items()},'figures':figures}


def self_test():
    cfg={'vehicle':{'reference_area_m2':2.},'execution':{'morph':{'transition_s':8.}}}
    # A two-step synthetic record is parser validation only; it is never a flight result.
    values=np.zeros((12,10));values[0]=40000;values[1]=2000;values[3]=np.arange(10)*100
    values[4]=10000;values[5]=100000;values[6]=.5;values[7]=6;values[8]=.2;values[9]=.02
    values[10]=200;values[11]=2000
    header={'kind':'header','schema':'plan-flight-evidence/1','sample_names':NAMES,
            'initial_state':{'attributes':{'s0':0,'t':0}}}
    info={'post_context':{'source':0,'target':1,'rate':.125,'fraction':0},'source_geometry':'A','target_geometry':'B',
          'fraction_start':0,'fraction_end':.125,'transition_start_s':0,'transition_started':True,'transition_locked':False,'CL_cmd':.1}
    dec={'kind':'decision','before':{'t':0,'CL_target':.1,'requested_w':.4},'t_end':1.,
         'execution':{'info':info,'truth_rollout':{'samples':values.tolist(),'dt':.5,'times':[0,.5],'alpha':[.1,.2],
                      'truth':True,'margins':[.1]*11}}}
    end={'kind':'outcome','t_end':1.,'range_km':.9,'V_end':2000.,'h_end':40000.,'n_switches':1}
    with tempfile.TemporaryDirectory(prefix='plan_trajectory_parser_') as temp:
        path=Path(temp)/'test.gz'
        with gzip.open(path,'wt',encoding='utf-8') as f:
            for x in (header,dec,end):f.write(json.dumps(x)+'\n')
        r=extract(path,cfg)
        assert [s['t_s'] for s in r['samples']]==[0.,.5,1.]
        assert [s['range_m'] for s in r['samples']]==[0.,400.,900.]
        assert all(s['CL_actual']==.1 and s['CD_actual']==.01 and s['CL_force_nominal_density']==.2 for s in r['samples'])
        assert [s['blend_fraction'] for s in r['samples']]==[0.,.0625,.125]
        assert r['checks']['transition_events']==1
    return {'parser_self_test':'PASS'}


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--repo',type=Path,default=DEFAULT_REPO)
    parser.add_argument('--root',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--benchmark',type=Path,help='Recorded engineering benchmark folder; never treated as acceptance flight')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()));return
    if args.benchmark:
        cfg_path=args.repo/'configs/plan_feasibility_20261201.yaml'
        cfg=yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
        source=args.benchmark/'flight.jsonl.gz' if args.benchmark.is_dir() else args.benchmark
        records={'engineering_base':extract(source,cfg)}
        provenance={'mode':'engineering_benchmark','formal_acceptance_case':False,'config_path':str(cfg_path),'config_sha256':sha(cfg_path)}
        out=args.out or DEFAULT_OPS/'benchmark_trajectory_preview'
    else:
        root=args.root or args.repo/REL_ROOT
        manifest,selected=formal_records(root)
        cfg=manifest['resolved_config']
        records={name:extract(r['evidence_path'],cfg) for name,(r,e) in selected.items()}
        for name,r in records.items():
            if r['header']['metadata']['identity']!=manifest['id']:raise ValueError('Raw formal identity mismatch')
            if r['header']['initial_state']['scenario']!=manifest['acceptance_cases'][0]['scenario']:
                raise ValueError('Wrong predefined acceptance scenario')
        provenance={'mode':'formal_acceptance_case0','experiment_identity':manifest['id'],
                    'source_commit':manifest['source']['commit'],'acceptance_case':0,'selection_rule':'fixed a priori, not outcome-ranked',
                    'methods':{name:entry for name,(r,entry) in selected.items()}}
        out=args.out or root/'report/representative'
    print(json.dumps(build_output(records,cfg,out,provenance),ensure_ascii=False,indent=2))


if __name__=='__main__':main()

