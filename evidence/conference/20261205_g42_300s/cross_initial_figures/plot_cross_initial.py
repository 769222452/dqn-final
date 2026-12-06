"""Plot all 40 frozen held-out initial states; never run or modify a flight."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent/'readable/results/report/cases.csv'
SEEDS=(17,23,41,59,83,97,101)

def main():
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    else:
        plt.rcParams['font.sans-serif']=['Noto Sans CJK SC','Microsoft YaHei','SimHei','DejaVu Sans']
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':12,'axes.labelsize':14,
        'xtick.labelsize':11,'ytick.labelsize':11,'axes.linewidth':.8,
        'axes.edgecolor':'#506070','text.color':'#253340','axes.labelcolor':'#253340',
        'xtick.color':'#506070','ytick.color':'#506070','pdf.fonttype':42,'ps.fonttype':42,
        'savefig.facecolor':'white','figure.facecolor':'white','legend.frameon':False})
    with SOURCE.open(encoding='utf-8-sig',newline='') as f:allrows=list(csv.DictReader(f))
    raw=[r for r in allrows if r['split']=='test']
    assert len(allrows)==656 and len(raw)==640
    index={(r['method_id'],r['scenario_id']):r for r in raw}
    assert len(index)==640
    ids=sorted({r['scenario_id'] for r in raw})
    assert len(ids)==40
    for r in raw:
        assert r['record_status']=='RECORDED'
        assert r['completed']=='True' and abs(float(r['t_end_s'])-300)<1e-6
        assert int(r['physical_violation_records'])==0
    output=[]
    for n,sid in enumerate(ids,1):
        b=index['fixed_constant',sid];c=index['morph_constant',sid]
        d=np.array([float(index['morph_s'+str(s),sid]['range_km']) for s in SEEDS])
        e=np.array([float(index['fixed_s'+str(s),sid]['range_km']) for s in SEEDS])
        row={'initial_state_number':n,'scenario_id':sid,'offset_h_m':float(b['offset_h_m']),
             'offset_V_mps':float(b['offset_V_mps']),'fixed_G42_with_OCP_no_RL_km':float(b['range_km']),
             'morph_with_OCP_no_RL_km':float(c['range_km']),
             'full_method_mean_km':float(d.mean()),'full_method_min_seed_km':float(d.min()),
             'full_method_max_seed_km':float(d.max()),'fixed_RL_mean_km':float(e.mean()),
             'full_minus_fixed_G42_with_OCP_m':float((d.mean()-float(b['range_km']))*1000),
             'RL_increment_with_morph_m':float((d.mean()-float(c['range_km']))*1000)}
        for seed,value in zip(SEEDS,d):row['full_method_seed_'+str(seed)+'_km']=float(value)
        output.append(row)
    with (OUT/'cross_initial_cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    x=np.arange(1,41)
    def values(name):return np.array([r[name] for r in output])
    navy='#18578B';gray='#778694';orange='#BE6C3A'
    def finish(fig,name):
        fig.savefig(OUT/(name+'.png'),dpi=280,bbox_inches='tight',pad_inches=.13)
        fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.13)
        plt.close(fig)
    def style(ax):
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',color='#E4E9EE',linewidth=.7,zorder=0)
        ax.tick_params(length=4,width=.8)
    fig,ax=plt.subplots(figsize=(11.4,4.7),layout='constrained')
    b=values('fixed_G42_with_OCP_no_RL_km');d=values('full_method_mean_km')
    style(ax)
    ax.vlines(x,b,d,color='#C9D7E3',linewidth=1.7,zorder=1)
    ax.plot(x,b,linestyle='none',marker='s',ms=4.8,mfc='white',mec=gray,mew=1.1,
            label='固定G42＋轨迹优化（无RL）',zorder=3)
    ax.errorbar(x,d,yerr=np.vstack([d-values('full_method_min_seed_km'),values('full_method_max_seed_km')-d]),
                fmt='o',ms=5.2,color=navy,ecolor=navy,elinewidth=1,capsize=2.2,
                label='完整方法（7种子均值及最小—最大范围）',zorder=4)
    ax.set(xlim=(.25,40.75),xlabel='未见初态编号',ylabel='300 s 航程 / km')
    ax.set_xticks([1,5,10,15,20,25,30,35,40])
    ax.margins(y=.13)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncols=2,fontsize=11,
              handletextpad=.5,columnspacing=1.5)
    finish(fig,'cross_initial_range_comparison')

    fig,ax=plt.subplots(figsize=(8.2,5.1),layout='constrained')
    style(ax);ax.grid(axis='x',color='#EEF1F4',linewidth=.6,zorder=0)
    cmap=colors.LinearSegmentedColormap.from_list('gain',[orange,'#FAFAF8',navy])
    scatter=ax.scatter(values('offset_h_m')/1000,values('offset_V_mps'),
        c=values('RL_increment_with_morph_m'),cmap=cmap,norm=colors.Normalize(-250,250),
        s=100,edgecolors='#647584',linewidths=.65,zorder=3)
    ax.set(xlim=(-2.15,2.15),ylim=(-110,110),xlabel='初始高度偏差 / km',ylabel='初始速度偏差 / (m/s)')
    ax.set_xticks([-2,-1,0,1,2]);ax.set_yticks([-100,-50,0,50,100])
    cb=fig.colorbar(scatter,ax=ax,pad=.035,shrink=.92,aspect=24,ticks=[-200,-100,0,100,200])
    cb.set_label('RL额外航程增量 / m（7种子均值）',fontsize=12,labelpad=12)
    cb.outline.set_visible(False)
    finish(fig,'cross_initial_RL_gain_map')

    summary={'source':'../readable/results/report/cases.csv','source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'held_out_scenarios':40,'seeds':list(SEEDS),'all_rows_retained':True,
        'nominal_excluded':True,'new_flights_or_training':False,
        'mean_full_method_minus_fixed_G42_with_OCP_m':float(values('full_minus_fixed_G42_with_OCP_m').mean()),
        'mean_RL_increment_with_morph_m':float(values('RL_increment_with_morph_m').mean()),
        'RL_gain_positive_scenarios_after_seed_average':int(sum(values('RL_increment_with_morph_m')>1e-6)),
        'RL_gain_negative_scenarios_after_seed_average':int(sum(values('RL_increment_with_morph_m') < -1e-6)),
        'errorbar_definition':'Min/max of the seven training seeds for each scenario, not a confidence interval.',
        'missing_baseline':'Fixed G42 with neither RL nor trajectory optimization has not been run.',
        'spatial_map':'Measured 40 points only; no spatial interpolation or inferred success boundary.'}
    (OUT/'FIGURE_MANIFEST.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
