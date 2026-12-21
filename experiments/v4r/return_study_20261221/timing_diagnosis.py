"""Post hoc terminal trade-offs of each intervention. No model changes."""
from argparse import ArgumentParser
from pathlib import Path
from io import BytesIO
from collections import Counter
import run
from return_study.records import require, put, encode, sha
from return_study.diagnose import csvfile
from timing_study.analysis import raw_timing, index, panel_contrasts, COMPLETE


def summary(refs, forks):
    results=[]
    for cid,b in sorted(refs.items()):
        if b["split"]!="fit":
            continue
        group=[v for (k,_,d,_),v in forks.items() if k==cid and d!=0]
        flown=[v for v in group if v["failure_category"] in COMPLETE]
        def axis(v):
            return abs(v["dD_km"])<=5,abs(v["dV_mps"])<=25
        checks=Counter(axis(v) for v in flown)
        require(all(v["hit"]==all(axis(v)) for v in flown), "inconsistent terminal result")
        signed=[v["G"]-b["G"] for v in group]
        results.append(dict(case_id=cid,target=b["target_id"],scenario=b["scenario_id"],
            goal_km=b["demand_km"],goal_mps=b["demand_mps"],base_category=b["failure_category"],
            base_km_error=b["dD_km"],base_speed_error=b["dV_mps"],n=len(group),
            changed_request=sum(v["unsaturated"]>0 for v in group),
            changed_execution=sum(v["first_difference_s"] is not None for v in group),
            changed_first_3s=sum(v["first_commit_changed"] for v in group),
            positive=sum(x>0 for x in signed),negative=sum(x<0 for x in signed),
            zero=signed.count(0.),best_return_change=max(signed,default=None),
            worst_return_change=min(signed,default=None),
            joint=checks[True,True],range_only=checks[True,False],
            speed_only=checks[False,True],neither=checks[False,False],
            incomplete=len(group)-len(flown),
            min_abs_range_error_km=min((abs(v["dD_km"]) for v in flown),default=None),
            min_abs_speed_error_mps=min((abs(v["dV_mps"]) for v in flown),default=None)))
    return results


def draw(refs,forks):
    """Same axes for baseline and measured alternatives within each task."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    from timing_study.figures import BLUE, RED, RULE
    fig=Figure(figsize=(13,6.9))
    axes=fig.subplots(2,4)
    cases=sorted(cid for cid,r in refs.items() if r["split"]=="fit")
    require(len(cases)==8,"wrong panel size")
    for ax,cid in zip(axes.flat,cases,strict=True):
        base=refs[cid]
        rows=[r for (c,t,d,l),r in forks.items() if c==cid and d and r["failure_category"] in COMPLETE]
        all_rows=rows+([base] if base["failure_category"] in COMPLETE else [])
        def limits(key,tolerance):
            span=[-tolerance,tolerance]+[v[key] for v in all_rows]
            pad=(max(span)-min(span))*.12
            return min(span)-pad,max(span)+pad
        ax.set_xlim(*limits("dD_km",5))
        ax.set_ylim(*limits("dV_mps",25))
        ax.add_patch(Rectangle((-5,-25),10,50,fc="#dbefeb",ec="#3e8c82",lw=1.2))
        ax.axhline(0,color=RULE,lw=.6,zorder=0)
        ax.axvline(0,color=RULE,lw=.6,zorder=0)
        for v in rows:
            ax.scatter(v["dD_km"],v["dV_mps"],s=31,color=BLUE,alpha=.68,edgecolors="white",lw=.5)
        if base in all_rows:
            ax.scatter(base["dD_km"],base["dV_mps"],marker="o",s=94,fc="none",ec=RED,lw=1.7)
        ax.set_title(f'{cid.split("_")[2]}  /  目标 {cid.split("_")[-1]}',fontsize=11)
        for edge in ("top","right"):
            ax.spines[edge].set_visible(False)
        for edge in ("left","bottom"):
            ax.spines[edge].set_color(RULE)
        ax.tick_params(length=3,color=RULE,labelsize=9)
    fig.subplots_adjust(left=.082,bottom=.112,right=.98,top=.845,wspace=.32,hspace=.44)
    fig.text(.53,.02,"航程误差 / km",ha="center",fontsize=12)
    fig.text(.012,.5,"末速误差 / (m/s)",va="center",rotation=90,fontsize=12)
    fig.legend([Line2D([],[],marker="o",ls="",ms=9,mec=RED,mew=1.6,mfc="none"),
                Line2D([],[],marker="o",ls="",ms=6,color=BLUE),
                Rectangle((0,0),1,1,fc="#dbefeb",ec="#3e8c82")],
               ["原策略","升力修正后的终点（可重合）","航程与末速同时达标"],
               ncol=3,loc="upper center",frameon=False,fontsize=11)
    return fig


def export(folder):
    import matplotlib as mpl
    from matplotlib import font_manager
    from timing_study.figures import INK
    spec,ident,data,sig=raw_timing(folder)
    require(spec["schema"]=="timing/1","expected main collection")
    parents,forks=index(spec,data["rows"],data["missing"])
    panel_contrasts(spec,parents,forks)
    table=summary(parents,forks)
    csvfile(folder/"terminal_tradeoffs.csv",table,list(table[0]))
    target=folder/"terminal"
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next(f for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if f in fonts)
    with mpl.rc_context({"font.family":font,"pdf.fonttype":42,"text.color":INK,
                         "xtick.color":INK,"ytick.color":INK}):
        fig=draw(parents,forks)
        hashes={}
        for fmt in ("pdf","png"):
            buf=BytesIO()
            opts={"metadata":{"CreationDate":None}} if fmt=="pdf" else {}
            fig.savefig(buf,format=fmt,dpi=260,**opts)
            put(target/("errors."+fmt),buf.getvalue())
            hashes[fmt]=sha(buf.getvalue())
        put(target/"manifest.json",encode(dict(study=ident,ledger=sig,files=hashes,
                                              script=sha(Path(__file__).read_bytes()))))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--main",type=Path,required=True)
    export(parser.parse_args().main)
