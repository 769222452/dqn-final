"""Create paper/slide and offline charts from full-duration endpoints only."""
from pathlib import Path
from collections import Counter
import os, math, csv, json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.collections import PatchCollection
from matplotlib import font_manager as fm
from scipy.spatial import ConvexHull
from design import HERE, PROTOCOL as P, require

def init_font():
    extra=os.environ.get('REACH_CJK')
    if extra:
        fm.fontManager.addfont(extra)
        cn=fm.FontProperties(fname=extra).get_name()
    else:
        cn=next((s for s in ('Microsoft YaHei','WenQuanYi Micro Hei','Noto Sans CJK SC','SimHei','PingFang SC')
                 if any(f.name==s for f in fm.fontManager.ttflist)),None)
    require(cn,'a Chinese font is needed for paper figures')
    plt.rcParams.update({'font.family':[cn,'DejaVu Sans'],'font.size':11.8,'text.color':'#162F42','axes.edgecolor':'#8095a4',
        'axes.labelcolor':'#203A4D','axes.labelsize':13.5,'axes.labelpad':8,'axes.axisbelow':True,
        'axes.spines.top':False,'axes.spines.right':False,'xtick.color':'#4A6474','ytick.color':'#4A6474',
        'axes.unicode_minus':False,'axes.linewidth':.85,'svg.fonttype':'path','pdf.fonttype':42,'svg.hashsalt':'reach5000'})
    return cn

MODES=['morph','fixed']
NAMES=['允许变构','固定构型']
COL=['#12698F','#AB4926']
FILL=['#ADD4E4','#EFC4A8']
TOL=P['tolerance']
dx,dy=TOL['range_km'],TOL['speed_mps']

def intervals(a,z):
    if not len(a):return 0,[]
    obs=np.sort(a[np.abs(a[:,1]-z)<=dy,0])
    iv=[]
    for x in obs:
        if iv and x-dx<=iv[-1][1]:iv[-1][1]=max(iv[-1][1],float(x+dx))
        else:iv.append([float(x-dx),float(x+dx)])
    return len(obs),iv

def hull(p):
    if len(p)<3 or np.linalg.matrix_rank(p-p[:1])<2:return []
    return p[ConvexHull(p).vertices].tolist()

def limits(ps):
    a=np.concatenate(ps,axis=0)
    if not len(a): return [1700,2500,950,1700]
    x,y=a.min(axis=0);X,Y=a.max(axis=0)
    return [math.floor((x-25)/50)*50,math.ceil((X+25)/50)*50,
            math.floor((y-35)/50)*50,math.ceil((Y+35)/50)*50]

def explorer(file,ps,bounds,byline,tag,foot):
    data=dict(p=[a.tolist() for a in ps],h=[hull(a) for a in ps],bounds=bounds,tag=tag,byline=byline,foot=foot,
              initial=max(bounds[2]+25,min(1050,bounds[3]-25)))
    page=(HERE/'explorer.html').read_text(encoding='utf8')
    require(page.count('__DATA__')==1,'template placeholder')
    file.write_text(page.replace('__DATA__',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))),encoding='utf8')

def axis(ax,bounds,section=False):
    l,r,b,t=bounds
    step=100 if r-l<=840 else 200
    ax.set(xlim=(l,r),ylim=(b,t),xticks=np.arange(math.ceil(l/step)*step,r+1,step),
           yticks=np.arange(math.ceil(b/100)*100,t+1,100),
           xlabel='目标航程 / km' if section else '1200 s 航程 / km',
           ylabel='目标末速 / (m/s)' if section else '末速 / (m/s)')
    ax.grid(True,lw=.7,color='#dfe8ee',axis='x' if section else 'both')
    ax.tick_params(labelsize=10.5,length=3.5,pad=5)
def save(fig,out,name):
    for ext in ('pdf','png','svg'):fig.savefig(out/(name+'.'+ext),dpi=300,facecolor='white')
    plt.close(fig)
def traces(ax,pts,i,small=False):
    if not len(pts):return
    # Opaque union in the single-method views. No interpolation, binning or density weighting.
    ax.add_collection(PatchCollection([Rectangle((x-dx,y-dy),2*dx,2*dy) for x,y in pts],
          lw=0,fc=FILL[i],ec='none',zorder=2))
    ax.scatter(*pts.T,marker=['o','D'][i],s=7.5 if small else 11,fc=COL[i],ec='white',lw=.21,zorder=3)
def chart(out,ps,bounds):
    init_font()
    fig,aa=plt.subplots(1,2,figsize=(14.5,6.7))
    fig.subplots_adjust(left=.071,right=.975,bottom=.137,top=.82,wspace=.24)
    for i,(a,p) in enumerate(zip(aa,ps)):
        axis(a,bounds)
        traces(a,p,i)
        a.set_title('%s    %d / 2500 条完整轨迹'%(NAMES[i],len(p)),loc='left',color=COL[i],fontsize=14,pad=12)
    fig.legend(handles=[Line2D([],[],linestyle='none',marker='o',color=COL[0],label='变构终点'),
          Line2D([],[],linestyle='none',marker='D',color=COL[1],label='固定构型终点'),
          Patch(fc='#C2D7DF',ec='none',label='终点可覆盖的目标范围（±5 km，±25 m/s）')],
          loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.996))
    save(fig,out,'01_coverage')
    l,r,b,t=bounds
    fig,aa=plt.subplots(1,2,figsize=(14.5,6.8))
    fig.subplots_adjust(left=.071,right=.975,bottom=.14,top=.83,wspace=.24)
    a,s=aa;axis(a,bounds)
    for i,p in enumerate(ps):
        if len(p):a.scatter(*p.T,marker=['o','D'][i],s=[10,9][i],ec='white',lw=.22,fc=COL[i],alpha=.81,zorder=3-i)
    a.set_title('a    完整仿真终点',loc='left',pad=12,fontsize=14)
    inc=50 if t-b<=800 else 100
    vel=list(range(math.ceil((b+dy)/inc)*inc,math.floor((t-dy)/inc)*inc+1,inc))
    if not vel:vel=[int((b+t)/2)]
    axis(s,[l,r,vel[0]-inc/2,vel[-1]+inc/2],True)
    s.set_yticks(vel)
    s.set_title('b    同一目标末速下的航程覆盖',loc='left',pad=12,fontsize=14)
    for z in vel:
        s.axhline(z+inc/2,lw=.55,color='#dfe8ee')
        for i,p in enumerate(ps):
            _,segments=intervals(p,z)
            s.add_collection(PatchCollection([Rectangle((x,z+(.07 if i==0 else -.31)*inc),X-x,.24*inc) for x,X in segments],fc=COL[i],ec='none'))
    fig.legend(handles=[Line2D([],[],marker=['o','D'][i],ms=6.4,lw=0,color=COL[i],label=NAMES[i]) for i in range(2)]+[
        Patch(fc='#b4c7d2',ec='none',label='同一行上方为允许变构，下方为固定构型')],loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.995))
    save(fig,out,'02_comparison')
def report(out,rows,audit):
    require(len(rows)==5000 and audit['validation']=='VALID' and audit['unique_pairs']==2500,'not a complete scan')
    ps=[np.asarray([[r['D_km'],r['V_mps']] for r in rows if r['mode']==m and r['complete']],float).reshape(-1,2) for m in MODES]
    bounds=limits(ps)
    with (out/'speed_sections.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['target_speed_mps','mode','sample_count','number_of_intervals','covered_length_km','intervals_km'])
        for z in range(bounds[2]+25,bounds[3]-24):
            for m,p in zip(MODES,ps):
                n,iv=intervals(p,z)
                w.writerow([z,m,n,len(iv),sum(x1-x0 for x0,x1 in iv),json.dumps(iv)])
    text=['# V4R  1200 s 航程与末速配对扫描','',
      '本次使用 2500 对相同的两段升力计划，每对各飞一次固定构型和允许变构，共 5000 次仿真。固定组锁定 F8D_01351。两组均采用同一个 L0 名义初态、模型失配、600 s 切换时刻和冻结的 V4R 认证执行链。',
      '','| 组别 | 完整终点 / 尝试 | 不同终点数（未舍入） | 样本航程极值 km | 样本末速极值 m/s |',
      '|---|---:|---:|---:|---:|']
    for i,p in enumerate(ps):
        ext=[('%.2f–%.2f'%(q.min(),q.max())) if len(q) else '无' for q in p.T]
        text.append('| %s | %d / 2500 | %d | %s | %s |'%(NAMES[i],len(p),len(set(map(tuple,p))),*ext))
    text.extend(['','固定组总切换数为 %d。变构组有 %d 条记录发生过实际切换。'%(audit['fixed_switches'],audit['nonzero_switch_morph']),
                '','## 各类结果（含全部未完成记录）','', '| 类别 | 允许变构 | 固定构型 |','|---|---:|---:|'])
    for k in sorted(set(audit['counts']['morph'])|set(audit['counts']['fixed'])):
        text.append('| %s | %d | %d |'%(k,audit['counts']['morph'].get(k,0),audit['counts']['fixed'].get(k,0)))
    pc=audit['paired_completion']
    text.extend(['','同一升力计划下，两组均完成 %d 对，只有允许变构组完成 %d 对，只有固定组完成 %d 对，两组都未完成 %d 对。'%(pc['both'],pc['morph_only'],pc['fixed_only'],pc['neither']),
         '','## 图的含义','',
         '只展示飞满 1200 s 且通过原判定的终点。每个终点对应航程 ±5 km、末速 ±25 m/s 的目标窗口，按并集展示，保留空隙。横纵轴极值可能来自不同轨迹。空白仅表示本轮没有实例。可选凸包仅用于观察采样边界。',
         '','每对升力计划只配到一个变构档位组合。两段各六档，36 种组合分层分配，每种出现 69 或 70 次。固定组与变构组均为 2500 次预算，覆盖范围仍受计划族和样本量影响。',
         '','本扫描没有指定需要命中的任务目标。原始记录为兼容仓库区域扫描保留了占位目标及其派生字段，这些字段不参与统计。完整飞行占比不等于任务命中率。这里无法推断理论可达域、扰动成功率或训练策略的独立收益。'])
    (out/'report_ZH.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    explorer(out/'explore.html',ps,bounds,'V4R  ·  L0 名义场景  ·  F8D2000B  ·  固定构型 F8D_01351',
      '2,500 对升力计划  /  5,000 条仿真',
      '允许变构 %d / 2500 条、固定构型 %d / 2500 条完成全程。每个升力计划对应一种变构档位组合。可选虚线仅表示样本凸包，空白表示本次没有样本支持。'%(len(ps[0]),len(ps[1])))
    chart(out,ps,bounds)
