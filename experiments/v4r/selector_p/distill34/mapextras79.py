"""Supplemental talk graphics. Cross-version differences are descriptive."""
from brief79 import *
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Patch
from maps79 import sha,check
import zipfile,json
def coverage():
    fig=plt.figure(figsize=(12,6.75))
    at(fig,.06,.926,'不同命中率门槛下的网格覆盖',20,True)
    line(fig,.06,.86,.95)
    ax=fig.add_axes([.103,.22,.845,.53])
    x=np.arange(4)
    labels=[50,80,90,95]
    for j,(s,lab,col) in enumerate([('fixed38','固定构型 R38（新版）','#617b98'),('morph17','允许变构 R17（旧版）','#147970')]):
        heights=[mt[s]['levels'][str(t)] for t in labels]
        rect=ax.bar(x+(j-.5)*.345,heights,width=.313,color=col,label=lab)
        ax.bar_label(rect,padding=4,fontsize=14,color=ink,weight='bold')
    ax.set_xticks(x,[f'≥ {a}%' for a in labels])
    ax.set_ylabel('达标网格数',fontproperties=cn,color=ink,fontsize=13,labelpad=10)
    ax.set_ylim(0,330);ax.set_yticks([0,75,150,225,300]);ax.set_axisbelow(True)
    ax.tick_params(colors=sub,labelsize=13,length=0,pad=9)
    ax.grid(axis='y',color='#dfe8ee',lw=.75)
    for t in ('top','right','left'):ax.spines[t].set_visible(False)
    ax.spines['bottom'].set_color('#bdcad5')
    ax.legend(loc='lower center',bbox_to_anchor=(.52,1.01),ncol=2,frameon=False,prop=FontProperties(fname=cn.get_file(),size=13),labelcolor=ink)
    at(fig,.515,.103,'单格命中率门槛',13,False,ink,'center')
    at(fig,.50,.039,'共 650 格，每格 100 例。两版独立抽样，同一格可同时满足多个门槛。',11.8,False,sub,'center')
    ship(fig,'06_不同命中率下的覆盖')
def diff():
    fig=plt.figure(figsize=(12.8,7.2))
    at(fig,.063,.93,'同一任务下，允许变构与固定构型的命中率差值',19,True)
    line(fig,.063,.866,.951)
    ax=fig.add_axes([.098,.164,.495,.642])
    z=grid('morph03')-grid('fixed38')
    a=max(10,int(10*np.ceil(np.abs(z).max()/10.)))
    delta=LinearSegmentedColormap.from_list('delta',['#9b3721','#e9945a','#f3f6f8','#53a2a6','#155177'])
    im=ax.pcolormesh(np.linspace(2075,2400,27),np.linspace(1175,1800,26),z,cmap=delta,
            vmin=-a,vmax=a,edgecolors=(1,1,1,.5),lw=.28,antialiased=True)
    ax.set_xticks([2075,2150,2200,2250,2300,2350,2400]);ax.set_yticks([1175,1300,1425,1550,1675,1800])
    ax.set_xlabel('目标航程 / km',fontproperties=cn,fontsize=13,color=ink,labelpad=5)
    ax.set_ylabel('目标末速 / (m/s)',fontproperties=cn,fontsize=13,color=ink,labelpad=8)
    ax.tick_params(colors=sub,labelsize=12,direction='out',length=3)
    for s in ax.spines.values():s.set_color('#95adbd')
    b=fig.colorbar(im,cax=fig.add_axes([.614,.164,.014,.642]),ticks=[-a,-a/2,0,a/2,a])
    b.ax.tick_params(labelsize=11,colors=sub,length=3)
    b.set_label('命中率差值 / 百分点',fontproperties=cn,fontsize=12,color=ink,labelpad=7)
    b.outline.set_linewidth(.5);b.outline.set_edgecolor('#afbdc8')
    r=stats['matched_R38_R03']
    balance=r['01']-r['10']
    check(int(z.sum())==balance,'incorrect net advantage')
    at(fig,.735,.774,'变构 R03 减固定 R38',14,True)
    at(fig,.735,.676,f'+{balance/650:.2f} 个百分点',20,True,'#155875')
    at(fig,.735,.599,f"净增加 {balance:,} 次命中",13,False,sub)
    line(fig,.735,.541,.949)
    for i,(t,num)in enumerate([('两组均命中',r['11']),('仅变构命中',r['01']),('仅固定命中',r['10']),('两组均未命中',r['00'])]):
        at(fig,.735,.47-i*.083,t,12.5)
        at(fig,.949,.47-i*.083,f'{num:,}',13,True,ink,'right')
    at(fig,.063,.040,'同一批 65,000 个目标与 L2 扰动，每格 100 对。蓝色表示变构组命中率更高，橙色表示固定组更高。',11.7,False,sub)
    ship(fig,'07_同任务配对命中率差值')
def pack():
    data="""# 区域命中率汇报图

投影汇报可直接插入 PNG。需要在 PowerPoint 中缩放时建议使用 SVG。PDF 供排版。

01 到 03 为指定的新版固定构型 R38 和旧版变构 R17。两组使用相同的网格边界与抽样规模，采用不同的训练流程和扰动样本。可以描述覆盖差异，不能将差值全部归因于变构。
04、05、07 使用新版的固定 R38 和变构 R03。目标、扰动、编号逐例一致，适用于报告这两套冻结策略的配对结果。
06 汇总 R38 与旧 R17 在不同命中率门槛下的网格数。每格样本量为 100，观察到 90 次成功不代表已证明真实概率达到 90%。

范围为 2,075 至 2,400 km 和 1,175 至 1,800 m/s。每格 12.5 km × 25 m/s，共 26 × 25 格。任务时长 1,200 s，必须正常飞完且满足原航程 ±5 km、末速 ±25 m/s 的判据。未命中、认证拒绝与物理越限均计入分母。浅色表示低命中率，图中不含空格、插值或外推。这里的范围仅表示相应策略在给定任务分布下的仿真表现。

grid.csv 每行包含同一格的坐标与三套策略各自的命中次数，每列的分母均为 100。sources.json 记录冻结身份、验收记录及输入文件 SHA-256。图中的版本号取最后一次被选中的模型轮次，和总训练轮数不同。
"""
    (OUT/'读图说明.md').write_text(data,encoding='utf-8-sig')
    items=sorted(p for p in OUT.iterdir()if p.is_file() and p.suffix in ('.png','.svg','.pdf','.csv','.json','.md'))
    check(len(items)==24,'delivery set')
    path=OUT/'区域命中率汇报图.zip'
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED)as z:
        for f in items:z.write(f,f.name)
    with zipfile.ZipFile(path) as z:
        check(z.testzip()==None and all(z.read(f.name)==f.read_bytes()for f in items),'zip')
    print(path,len(items),path.stat().st_size,sha(path.read_bytes()))
if __name__=='__main__':coverage();diff();pack()
