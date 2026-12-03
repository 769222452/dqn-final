"""Scientific plots from extracted records only; PNG/PDF plus machine-readable CSV."""
from datetime import datetime, timezone
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from evidence import ROOT, csv_write, read_json, write

COLORS=['#205C8D','#138C8B','#BE5935','#80549A','#AB7A22','#6C8394','#2E7D4A']
SELECTED=[('experiments/aoa_fix/surrogate_local/flights/v16_surrogate_c025','V16 常值 CL'),
          ('experiments/aoa_fix/surrogate_local/flights/final_consistent_c025','攻角修正 常值 CL'),
          ('experiments/improve/sweep_aligned_minimal_first/0.025','改进执行层 常值 CL')]


def style():
    names={f.name for f in font_manager.fontManager.ttflist}
    font=next((n for n in ['Microsoft YaHei','SimHei','Noto Sans CJK SC','SimSun'] if n in names),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':10,
                         'axes.labelsize':10,'legend.fontsize':9,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.linewidth':.7,'lines.linewidth':1.5,
                         'pdf.fonttype':42,'savefig.facecolor':'white','figure.facecolor':'white'})


def save(fig,out,name):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/(name+'.png'),dpi=220,bbox_inches='tight')
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',metadata={'CreationDate':datetime(2026,12,3,tzinfo=timezone.utc)})
    plt.close(fig)


def series(ax,values,key,label,color):
    # No synthetic fill or extrapolation. NaNs break lines at missing values.
    x=[v['time_s'] for v in values]
    y=[v.get(key) if v.get(key) is not None else float('nan') for v in values]
    ax.plot(x,y,label=label,color=color)


def decorate(ax,xlabel='时间 / s'):
    ax.set_xlabel(xlabel);ax.grid(axis='y',alpha=.18,linewidth=.6)


def make(out,rows,tables,archive,formal):
    style();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    registry=[]
    # The 3 nominal constant-CL arms are preselected by execution-layer role, not outcome.
    chosen=[(cid,label) for cid,label in SELECTED if cid in tables]
    plot_specs=[('01_flight_states','states',[('height_km','高度 / km'),('speed_mps','速度 / m/s'),('range_km','航程 / km'),('gamma_deg','航迹角 / °')]),
                ('04_aerodynamics','slots',[('CL','升力系数'),('CD','压差阻力系数'),('LD','升阻比')]),
                ('05_constraints','slots',[('q_dyn_Pa','动压 / Pa'),('heat_W_m2','热流 / W/m²'),('n_g','过载 / g')])]
    for name,table,fields in plot_specs:
        fig,axes=plt.subplots(2,2,figsize=(9,5.5),layout='constrained') if len(fields)==4 else plt.subplots(1,3,figsize=(11,3.3),layout='constrained')
        data=[]
        for (key,title),ax in zip(fields,np.asarray(axes).flat):
            for j,(cid,label) in enumerate(chosen):series(ax,tables[cid][table],key,label,COLORS[j])
            ax.set_ylabel(title);decorate(ax)
            if name=='05_constraints':
                lim={'q_dyn_Pa':80000,'heat_W_m2':2e6,'n_g':3}[key]
                ax.axhline(lim,color='#6E7479',linestyle='--',linewidth=1)
        np.asarray(axes).flat[0].legend(frameon=False)
        for cid,label in chosen:data.extend(dict(case_id=cid,arm=label,**v) for v in tables[cid][table])
        csv_write(out,name+'.csv',data);save(fig,out,name)
        registry.append({'figure':name,'source_cases':[c for c,_ in chosen],'scope':'Nominal development traces; not 21-state average, retrained PI, or fixed/morph ablation'})
    # Recorded source/target IDs and progress, not a reconstruction of intermediate geometry.
    fig,axes=plt.subplots(len(chosen),2,figsize=(10,7),layout='constrained',squeeze=False);data=[]
    for i,(cid,label) in enumerate(chosen):
        v=tables[cid]['transitions'];a,b=axes[i]
        a.step([r['time_s'] for r in v],[r['source_index'] for r in v],where='post',label='源构型',color=COLORS[0])
        a.step([r['time_s'] for r in v],[r['target_index'] for r in v],where='post',label='目标构型',color=COLORS[1],linestyle='--')
        b.plot([r['time_s'] for r in v],[r['fraction'] for r in v],color=COLORS[1])
        for r in v:
            if r['transition_started']:b.axvline(r['time_s'],alpha=.25,color=COLORS[2],linewidth=.6)
        a.set_ylabel(label+'\n构型索引');b.set_ylabel('记录的过渡进度');b.set_ylim(-.05,1.05)
        for ax in [a,b]:decorate(ax)
        data.extend(dict(case_id=cid,**r) for r in v)
    axes[0,0].legend(frameon=False);csv_write(out,'02_geometry_transitions.csv',data);save(fig,out,'02_geometry_transitions')
    registry.append({'figure':'02_geometry_transitions','scope':'3 s pre-context snapshots; starts marked, no inferred missing post-state'})
    # Explicit phase differences from matching nominal constant-CL traces.
    indexed={r['case_id']:r for r in rows};base=indexed[chosen[0][0]];phase=[]
    for cid,label in chosen[1:]:
        for a,b in [(0,90),(90,300),(0,300),(0,1200)]:
            x=next(w for w in indexed[cid]['windows'] if (w['start_s'],w['end_s'])==(a,b))
            y=next(w for w in base['windows'] if (w['start_s'],w['end_s'])==(a,b))
            delta=x['range_increment_km']-y['range_increment_km'] if x['range_increment_km'] is not None and y['range_increment_km'] is not None else None
            phase.append({'case_id':cid,'reference':base['case_id'],'arm':label,'start_s':a,'end_s':b,'range_difference_km':delta,
                          'status':'DESCRIPTIVE_NOMINAL_EXECUTION_COMPARISON_NOT_MORPH_CAUSAL_EFFECT'})
    fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
    for j,(_,label) in enumerate(chosen[1:]):
        vals=[p['range_difference_km'] for p in phase if p['arm']==label]
        ax.bar(np.arange(4)+(j-.5)*.3,vals,.29,label=label,color=COLORS[j+1])
    ax.set_xticks(range(4),['0–90 s','90–300 s','0–300 s','0–1200 s']);ax.set_ylabel('相对 V16 的阶段航程差 / km');ax.axhline(0,color='#555',lw=.7)
    ax.legend(frameon=False);decorate(ax,'观察区间（后两项为累计）')
    csv_write(out,'03_phase_differences.csv',phase);save(fig,out,'03_phase_differences')
    registry.append({'figure':'03_phase_differences','scope':'Intervals overlap; do not sum the four columns or infer standalone 300 s task'})
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained');smooth=[]
    for j,(cid,label) in enumerate(chosen):
        slots=tables[cid]['slots'];series(axes[0],slots,'alpha_deg',label,COLORS[j])
        selected=[v for v in slots if 150<=v['time_s']<=180];series(axes[1],selected,'alpha_deg',label,COLORS[j])
        smooth.extend(dict(case_id=cid,**v) for v in slots)
    axes[0].legend(frameon=False);axes[1].set_xlim(150,180)
    for ax in axes:ax.set_ylabel('攻角 / °');decorate(ax)
    csv_write(out,'06_angle_of_attack.csv',smooth);save(fig,out,'06_angle_of_attack')
    registry.append({'figure':'06_angle_of_attack','scope':'Full record and fixed 150–180 s detail; smoothness metrics in phases.csv'})
    # Every held-out cell, including the failed seed59 cell, is retained and visible.
    matrix=np.asarray(archive['matrix_seed_by_scenario']);seeds=[r['seed'] for r in archive['rows']];records=[]
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout='constrained',gridspec_kw={'width_ratios':[1,1.7]},sharey=True)
    for i,seed in enumerate(seeds):
        y=np.sort(matrix[i])
        for ax in axes:ax.step(y,np.arange(1,len(y)+1)/len(y),where='post',label=str(seed),color=COLORS[i])
        records.extend({'seed':seed,'scenario_id':sid,'range_difference_km':float(val)} for sid,val in zip(archive['scenario_ids'],matrix[i]))
    for ax in axes:ax.axvline(0,color='#555',lw=.7)
    axes[1].set_xlim(-20,25);axes[1].legend(title='训练种子',frameon=False,ncol=4,loc='lower right')
    axes[0].set_ylabel('经验累计比例');decorate(axes[0],'全范围航程差 / km');decorate(axes[1],'局部放大：航程差 / km')
    csv_write(out,'07_unseen_initial_states.csv',records);save(fig,out,'07_unseen_initial_states')
    fig,ax=plt.subplots(figsize=(9,3.8),layout='constrained');seedrows=[]
    for i,r in enumerate(archive['rows']):
        mean=r['mean_gain_km'];lo,hi=r['statistics']['interval']
        ax.errorbar(i,mean,yerr=[[max(0,mean-lo)],[max(0,hi-mean)]],fmt='o',color=COLORS[i],capsize=4)
        seedrows.append({'seed':r['seed'],'mean_gain_km':mean,'ci_low':lo,'ci_high':hi,'n':r['paired_scenarios'],
                         'recorded_DONE':r['recorded_DONE_count'],'stops':r['stops'],'nominal_gain_km':r['nominal_gain_km']})
    ax.set_xticks(range(len(seeds)),seeds);ax.axhline(0,color='#555',lw=.7);ax.set_ylabel('40 个扰动初态平均航程差 / km');decorate(ax,'独立训练种子')
    csv_write(out,'08_training_seeds.csv',seedrows);save(fig,out,'08_training_seeds')
    registry.extend([{'figure':'07_unseen_initial_states','scope':'Historical V16 seven-seed archive, full task; left includes failure and full support, right is -20 to 25 km zoom of the same ECDF; no records removed'},
                     {'figure':'08_training_seeds','scope':'Descriptive paired scenario bootstrap 95%; five ensemble members not independent seeds'}])
    module=[]
    labels={'B-A':'轨迹优化相关差异','C-B':'非学习条件下的变构差异','D-C':'变构条件下的学习差异','D-E':'学习条件下的变构差异'}
    for k,v in formal.items():module.append({'contrast':k,'meaning':labels[k],'status':v['status'],'issues':v['issues']})
    fig,ax=plt.subplots(figsize=(10,2.8),layout='constrained');ax.axis('off')
    table=ax.table(cellText=[[r['contrast'],r['meaning'],'缺少完整可比证据'] for r in module],
                   colLabels=['对照','归因对象','证据状态'],loc='center',cellLoc='left',colWidths=[.12,.45,.4])
    table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,2)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor('#D6DEE5');cell.set_linewidth(.6)
        if i==0:cell.set_facecolor('#205C8D');cell.get_text().set_color('white')
        elif i%2:cell.set_facecolor('#F0F5F8')
    csv_write(out,'09_module_attribution.csv',module);save(fig,out,'09_module_attribution')
    registry.append({'figure':'09_module_attribution','scope':'Missing groups shown, never treated as zero effect'})
    # Per-case plots ensure no trajectory is hidden by the illustrative three-arm layout.
    fields=[('states','range_km','航程 / km'),('states','height_km','高度 / km'),('states','speed_mps','速度 / m/s'),
            ('states','gamma_deg','航迹角 / °'),('states','specific_energy_MJ_kg','比机械能 / MJ/kg'),('slots','alpha_deg','攻角 / °'),
            ('slots','CL','升力系数'),('slots','CD','压差阻力系数'),('slots','LD','升阻比'),
            ('slots','q_dyn_Pa','动压 / Pa'),('slots','heat_W_m2','热流 / W/m²'),('slots','n_g','过载 / g')]
    for i,(cid,tab) in enumerate(tables.items()):
        if not tab['slots']:continue
        fig,axes=plt.subplots(4,3,figsize=(10,10),layout='constrained')
        for ax,(kind,key,label) in zip(axes.flat,fields):
            series(ax,tab[kind],key,'',COLORS[0]);ax.set_ylabel(label);decorate(ax)
            if not tab[kind] or all(v.get(key) is None for v in tab[kind]):ax.text(.5,.5,'未记录',ha='center',transform=ax.transAxes,color='#777')
        name='case_'+str(i).zfill(3)
        save(fig,out/'cases',name)
        registry.append({'figure':'cases/'+name,'source_cases':[cid],'scope':'Every available archived trace; blank panels mean missing records'})
    write(out,'FIGURE_INDEX.json',registry)
    return registry
