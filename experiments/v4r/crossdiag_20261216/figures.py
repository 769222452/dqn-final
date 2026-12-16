"""Reproducible paired outcome plots. Each tile keeps its original case."""
import csv
from pathlib import Path

def read_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def draw(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from matplotlib.patches import FancyBboxPatch
    for path in ("C:/Windows/Fonts/msyh.ttc","/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(path).is_file():
            fm.fontManager.addfont(path)
            matplotlib.rcParams["font.family"]=fm.FontProperties(fname=path).get_name()
            break
    matplotlib.rcParams.update({"axes.unicode_minus":False,"svg.fonttype":"path",
                                 "font.size":11, "figure.facecolor":"white"})
    ink="#15334D"
    grey="#4F6679"
    dark="#195A78"
    teal="#4D968E"
    amber="#C58142"
    pale="#E6EDF1"

    def tile(ax,x,y,color,s,w=.9,h=.84,fs=11,ink_color="white"):
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0,rounding_size=0.055",
                                     lw=0,facecolor=color))
        if s:
            ax.text(x,y,s,color=ink_color,ha="center",va="center",fontsize=fs,weight="bold")

    def label(ax,x,y,s,sz=11,c=ink,align="center",weight="normal"):
        ax.text(x,y,s,ha=align,va="center",color=c,fontsize=sz,weight=weight)

    def export(fig,name):
        for ext in ("png","svg"):
            fig.savefig(out/(name+"."+ext),dpi=205,bbox_inches="tight",pad_inches=.10)
        plt.close(fig)

    import json
    data=read_rows(out/"crossed_64.csv")
    original=json.loads((out/"diagnostic.json").read_bytes())["distribution"]["empirical"]
    footprint(out,plt,original,read_rows(out/"training_800.csv"),data)
    table={(r["target"],r["environment"]):r for r in data}
    targets=sorted({r["target"] for r in data})
    envs=sorted({r["environment"] for r in data})
    hit=lambda r,a:int(r[a+"_hit"]=="True")
    fig,ax=plt.subplots(figsize=(13.35,7.5))
    ax.axis("off")
    ax.set(xlim=(-4.8,10.0),ylim=(9.88,-1.88))
    label(ax,-4.64,-1.53,"目标",11,grey,"left")
    label(ax,-2.93,-1.53,"航程 / km",11,grey)
    label(ax,-1.29,-1.53,"末速 / (m/s)",11,grey)
    label(ax,3.5,-1.53,"相同目标在 8 个扰动场景下的配对结果",13,ink,weight="bold")
    label(ax,9.02,-1.53,"命中数",12,ink,weight="bold")
    for j in range(8):
        label(ax,j,-.80,f"E{j+1}",11,grey)
    for j,a in enumerate(("学生","教师")):
        label(ax,8.50+1.07*j,-.80,a,11,grey)
    for i,t in enumerate(targets):
        row=[table[t,e] for e in envs]
        label(ax,-4.64,i,t[-2:],12,ink,"left","bold")
        label(ax,-2.25,i,f'{float(row[0]["range_target"]):.2f}',11,ink,"right")
        label(ax,-.66,i,f'{float(row[0]["speed_target"]):.2f}',11,ink,"right")
        for j,r in enumerate(row):
            category=hit(r,"SS")+2*hit(r,"TT")
            tile(ax,j,i,[pale,teal,amber,dark][category],["–","学","师","双"][category],
                 ink_color=grey if not category else "white")
        for j,k in enumerate(("SS","TT")):
            n=sum(hit(r,k) for r in row)
            label(ax,8.50+1.07*j,i,str(n)+"/8",11,ink,weight="bold")
    for y in (-.49,3.5,7.5):
        ax.plot([-4.65,9.95],[y,y],color="#BDCCD5",lw=.9)
    for i,(a,name) in enumerate((("SS","学生命中数"),("TT","教师命中数"))):
        y=8.0+.64*i
        label(ax,-4.64,y,name,11,ink,"left","bold")
        for j,e in enumerate(envs):
            label(ax,j,y,str(sum(hit(table[t,e],a) for t in targets))+"/8",10,grey)
        label(ax,8.5+i*1.07,y,f"{sum(hit(r,a) for r in data)}/64",11,dark,weight="bold")
    for x,c,s,name in [(-4.30,dark,"双","两者命中"),(-.86,teal,"学","仅学生命中"),
                        (2.97,amber,"师","仅教师命中"),(6.8,pale,"–","两者未命中")]:
        tile(ax,x,9.58,c,s,.53,.56,10,grey if c==pale else "white")
        label(ax,x+.42,9.58,name,11,ink,"left")
    export(fig,"crossed_grid")

    rows=read_rows(out/"paired_32.csv")
    rows.sort(key=lambda x:(x["hard"]!="True",x["case"]))
    fig,ax=plt.subplots(figsize=(12,9))
    ax.axis("off")
    ax.set(xlim=(-.2,14.1),ylim=(18.14,-2.05))
    keys=[("SS","学→学"),("TS","师→学"),("ST","学→师"),("TT","师→师")]
    palette={"COMPLETED_HIT":(dark,"中"),"COMPLETED_MISS":(pale,"–"),
             "CERTIFICATION_REJECTED":("#B97F49","拒"),"PHYSICAL_CONSTRAINT_VIOLATION":("#9E5660","越"),
             "AERODYNAMIC_MODEL_DOMAIN_EXIT":("#797490","域"),"EXECUTION_REJECTED":("#884F2B","执")}
    for off,start in ((0.,0),(7.35,16)):
        label(ax,off,-1.57,"案例编号",11,grey,"left")
        for j,(k,name) in enumerate(keys):
            label(ax,off+2.77+j*1.14,-1.57,name,11,ink,weight="bold")
        for i,r in enumerate(rows[start:start+16]):
            y=i-.58
            if r["hard"]=="True":
                ax.plot([off-.08,off-.08],[y-.38,y+.38],color=teal,lw=3)
            label(ax,off+.11,y,r["case"].replace("ld_","").replace("_"," "),10,ink,"left")
            for j,(k,_) in enumerate(keys):
                color,s=palette[r[k+"_failure_category"]]
                tile(ax,off+2.77+j*1.14,y,color,s,1.025,.82,10,grey if color==pale else "white")
    label(ax,0,15.77,"左侧绿色竖线标出历史 128 个困难案例中本次抽到的 14 例。箭头前为前 48 秒，箭头后为后续策略。",10,grey,"left")
    for j,(color,s,name) in enumerate([(*v,t) for v,t in zip(palette.values(),
                       ("命中","正常飞完未命中","认证拒绝","物理越限","模型域退出","执行拒绝"))]):
        x=[.18,1.89,4.91,7.10,9.33,11.86][j]
        tile(ax,x,17,color,s,.49,.62,9,grey if color==pale else "white")
        label(ax,x+.37,17,name,10,ink,"left")
    export(fig,"paired_sequences")


def footprint(root,plt,source,rows,grid):
    """Original feasible endpoints, training design and diagnostic target locations."""
    from matplotlib.ticker import MultipleLocator
    import numpy as np
    fig,axes=plt.subplots(1,2,figsize=(13.4,5.5),sharex=True,sharey=True)
    palette=("#235E83","#AE653A")
    for j,ax in enumerate(axes):
        ax.set(xlim=(1750,2400),ylim=(964,1700),xlabel="目标航程 / km" if j else "航程 / km")
        ax.set_axisbelow(True)
        ax.grid(lw=.65,color="#E1E9EE")
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_color("#688194")
        ax.tick_params(labelsize=10,colors="#324E63")
        ax.xaxis.set_major_locator(MultipleLocator(100))
        ax.yaxis.set_major_locator(MultipleLocator(100))
        for kind,col,marker,name in zip(("fixed","morph"),palette,("o","^"),("固定","允许变构")):
            p=source[kind]
            xy=np.asarray(p["polygon"]+[p["polygon"][0]])
            ax.plot(*xy.T,color=col,lw=1.45 if j==0 else .8,alpha=1 if j==0 else .42,ls="-" if kind=="fixed" else "--")
            if not j:
                ax.scatter(*np.asarray(p["endpoints"]).T,s=25,color=col,marker=marker,ec="white",lw=.48,
                           label=f'{name}  {p["feasible"]}/{p["attempts"]}',zorder=3)
    axes[0].set_ylabel("末速 / (m/s)")
    axes[0].legend(loc="upper left",frameon=False,fontsize=10)
    axes[0].set_title("历史扫描的有效终点与凸包",fontsize=13,color="#15334D",pad=14,weight="bold")
    right=axes[1]
    right.set_title("原 800 个训练目标与本次 8 个交叉目标",fontsize=13,color="#15334D",pad=14,weight="bold")
    for g,c,s in zip(("F","M"),palette,("o","^")):
        q=[(float(r["target_range_km"]),float(r["target_speed_mps"])) for r in rows if r["stratum"]==g]
        right.scatter(*np.asarray(q).T,c=c,s=10,alpha=.56,lw=0,marker=s,label=g+" 层训练目标")
    loc=dict(F1=(-44,-20),F2=(14,-24),F3=(-40,27),F4=(-33,12),
             M1=(-4,30),M2=(-19,-30),M3=(19,22),M4=(30,-21))
    for k,v in {r["target"][-2:]:(float(r["range_target"]),float(r["speed_target"])) for r in grid}.items():
        right.scatter(*v,s=60,facecolor="#1F344C",edgecolor="white",lw=1.2,zorder=5)
        right.annotate(k,v,xytext=loc[k],textcoords="offset points",ha="center",va="center",weight="bold",
                       fontsize=10,color="#152E44",arrowprops=dict(arrowstyle="-",lw=.9,color="#223A53",
                           shrinkB=4),bbox=dict(facecolor="white",alpha=.88,edgecolor="none",pad=.7))
    right.legend(loc="upper left",frameon=False,fontsize=10,markerscale=2)
    fig.tight_layout(w_pad=1.4)
    for ext in ("png","svg"):
        fig.savefig(root/("target_coverage."+ext),dpi=190,bbox_inches="tight",pad_inches=.1)
    plt.close(fig)
