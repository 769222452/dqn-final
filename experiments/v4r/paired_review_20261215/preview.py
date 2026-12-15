"""Offline sampling preview. Writes manifests and a coverage plot, never invokes a model."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from target_rl import config
from target_rl.plan_identity import content_hash, file_sha256
from target_rl.v4r import paired_design as design
from .audit import read, canonical, check, EXPERIMENT, LEDGER
from .coverage_audit import _clip


def display_design(old, new, obs, boundary, output):
    for family in ('Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'SimSun'):
        if family in font_manager.get_font_names():
            plt.rcParams['font.sans-serif'] = [family]
            break
    else:
        raise ValueError('CJK font required to plot coverage')
    plt.rcParams.update({'pdf.fonttype':42, 'axes.unicode_minus': False, 'font.size':10,
                         'text.color':'#223950', 'axes.labelcolor':'#223950',
                         'xtick.color':'#405367','ytick.color':'#405367'})
    fig,axs=plt.subplots(1,3,figsize=(14.6,4.9),sharey=True)
    fig.subplots_adjust(left=.065,right=.984,bottom=.24,top=.87,wspace=.10)
    axs[0].set_ylabel('目标末速 / (m/s)')
    for ax,title in zip(axs,['原种子 17 训练集 · 800 个目标','停机时仅固定命中 · 78 个目标','新采样预览 · 尚未训练']):
        ax.set_title(title,pad=13,fontsize=12,weight='bold')
        ax.set(xlim=(1770,2410),ylim=(1010,1660),xticks=[1800,1950,2100,2250,2400],
               yticks=np.arange(1050,1660,100),xlabel='目标航程 / km')
        ax.spines[['top','right']].set_visible(False)
        for side in ['left','bottom']:
            ax.spines[side].set_color('#93a6b5')
        ax.grid(color='#e4eaf0',lw=.65)
        ax.set_axisbelow(True)
        ax.fill(*boundary.T,color='#dfe8f1',zorder=1)
        ax.plot(*np.vstack([boundary,boundary[0]]).T,color='#50677f',lw=1.2,zorder=2)
    for ax,rows in [(axs[0],old),(axs[2],new)]:
        for s,color,mark in [('F','#216394','o'),('M','#00867c','^')]:
            pts=np.array([[r['target']['range_km'],r['target']['speed_mps']] for r in rows
                          if r['case_id'].endswith('_'+s)])
            ax.scatter(*pts.T,c=color,marker=mark,s=11 if s=='F' else 15,edgecolors='none',
                       alpha=.72,zorder=3,label=s+' 类')
        ax.legend(ncol=2,loc='upper left',frameon=False,handletextpad=.3,columnspacing=1)
    axs[1].scatter(*obs.T,marker='o',s=21,c='#bd542e',edgecolors='white',linewidths=.35,zorder=4)
    fig.text(.515,.036,'蓝灰色区域表示原训练目标的抽样范围。中图只画已配对且仅固定命中的目标，右图展示独立备选方案。',
             ha='center',color='#475e72',fontsize=10)
    for ext in ('png','pdf'):
        fig.savefig(output/('coverage.'+ext),dpi=200,facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('historical','archive','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    old=read(args.historical)
    check(content_hash(old)=='b5a81ca004d61c1c1eb55952f4eba244bc629b2bac3d48f0868e1b45a5e69998','training data')
    report=read(args.archive/'report.json')
    check(report['original_experiment']==EXPERIMENT and report['flight_ledger']==LEDGER and
          report['files']['fixed_only.csv']==file_sha256(args.archive/'fixed_only.csv'),'audit snapshot')
    with (args.archive/'fixed_only.csv').open(encoding='utf-8-sig') as f:
        obs=np.asarray([(float(t['target_km']),float(t['target_mps'])) for t in csv.DictReader(f)])
    check(obs.shape==(78,2),'fixed-only cases')
    cfg=config.load(config.ROOT/'configs/v4r_decision_restart_s23.yaml')
    defs = [(f'train_s{k}', v, 'collect') for k,v in design.TRAIN.items()] + [('development',design.DEV,'evaluate')]
    histories = {}
    targets,ids=set(),set()
    args.out.mkdir(parents=True,exist_ok=False)
    for name,seeds,stage in defs:
        cases,meta=design.design(cfg,seeds,stage)
        here={(c['target']['range_km'],c['target']['speed_mps']) for c in cases}
        draws={c['scenario_id'] for c in cases}
        check(not targets.intersection(here) and not ids.intersection(draws),'cohort collision')
        targets.update(here)
        ids.update(draws)
        histories[name]=meta
        (args.out/(name+'.json')).write_bytes(canonical(cases))
    spec=cfg['targets']['v2']
    polygon=np.array(design.region(cfg)['region'])/spec['scale']
    boundary=_clip(polygon,polygon,spec['margin'])*spec['scale']
    display_design(old,read(args.out/'train_s17.json'),obs,boundary,args.out)
    (args.out/'preview.json').write_text(json.dumps(dict(status='DESIGN_ONLY',fits=0,flights=0,
        cohorts=histories,config_sha256=content_hash(cfg),sampler_sha256=file_sha256(design.__file__)),
        indent=2),encoding='utf8')
    print(len(ids),'disjoint scenario IDs,',len(targets),'distinct targets, no training or test')


if __name__=='__main__':
    main()
