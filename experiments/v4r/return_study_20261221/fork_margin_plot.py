"""Post hoc inspection of the eight unmodified V3 flights. One trace per task."""
from io import BytesIO

import run
from return_study.records import put, require
from return_study.diagnose import csvfile


def draw(cases, out):
    import matplotlib as mpl
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.figure import Figure
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                             "PingFang SC", "SimHei") if f in fonts)
    require(len(cases)==8 and len({r['case_id'] for r, _ in cases})==8, "paired panel")
    ink, grey = "#213D50", "#526774"
    colors = ["#205982", "#298680", "#BD6836", "#754D75"]
    styles = ["-", (0,(5,2)), (0,(3,1)), "-"]
    def line(i):
        return dict(color=colors[i], ls=styles[i], lw=1.9)
    values = []
    with mpl.rc_context({"font.family":font, "pdf.fonttype":42, "axes.unicode_minus":False}):
        fig = Figure(figsize=(11.8,4.25))
        axs = fig.subplots(1,2)
        fig.subplots_adjust(left=.078, right=.978, top=.776, bottom=.153, wspace=.21)
        for j, ax in enumerate(axs):
            panel = [(r,x) for r,x in cases if r["target_id"]==f"fork_goal_{j}"]
            for r,x in sorted(panel, key=lambda p:p[0]["case_id"]):
                sid = int(r["scenario_id"].removeprefix("L2_"))-43960000
                tx = [q for q in x["transactions"] if q["mach"] is not None and q["t"] >= 900]
                times = [q["t"]+3 for q in tx]
                ys = [q["mach"]["truth"] for q in tx]
                for q, tm, y in zip(tx, times, ys, strict=True):
                    values.append(dict(case_id=r["case_id"], scenario_id=r["scenario_id"],
                        target_id=r["target_id"], t_start=q["t"], t_end=tm, truth_M_min_minus_3_5=y,
                        lower_alt_m=q["altitude"]["truth"], oracle_attempts=q["oracle_events"]))
                require(times[-1]==r["t_end"] and r["arm"]=="base" and r["t"]==600, "baseline trace")
                ax.plot(times, ys, **line(sid))
                mark = {"COMPLETED_HIT":"o","COMPLETED_MISS":"s","CERTIFICATION_REJECTED":"X"}[r["failure_category"]]
                ax.scatter([times[-1]], [ys[-1]], s=69, marker=mark, facecolors=colors[sid],
                           edgecolors="white",lw=.8, zorder=4, clip_on=False)
            ax.set_xlim(900,1207)
            ax.set_ylim(-.018,.68)
            ax.set_xticks(range(900,1201,60))
            ax.set_yticks([0,.15,.30,.45,.60])
            ax.grid(axis="y",color="#DFE8EC",lw=.7)
            ax.spines[["top","right"]].set_visible(False)
            ax.spines[["bottom","left"]].set_color("#A4B7C0")
            ax.axhline(0,color=grey,lw=.75)
            ax.tick_params(axis="both",colors=ink, labelsize=10)
            ax.set_xlabel("时间 / s",color=ink,fontsize=10.8)
            ax.set_title(f"目标 {j+1}     {r['goal_km']:.3f} km   /   {r['goal_mps']:.3f} m/s",
                         fontsize=11,color=ink,pad=9)
        axs[0].set_ylabel("马赫数下限裕度   M − 3.5",color=ink,fontsize=10.8)
        key = [Line2D([],[],**line(i), label=str(43960000+i)) for i in range(4)]
        key.extend(Line2D([],[],marker=m,linestyle="none",color=grey,label=l,markersize=7)
                   for m,l in (("o","命中"), ("s","飞完未命中"),("X","认证拒绝")))
        fig.legend(handles=key,ncol=7,loc="upper center",bbox_to_anchor=(.516,.995),
                   frameon=False,fontsize=10.5,labelcolor=ink, columnspacing=1.3,handletextpad=.55)
        for ext in ("png","pdf"):
            buf = BytesIO()
            fig.savefig(buf,format=ext,dpi=300, metadata={"CreationDate": None} if ext=="pdf" else {})
            put(out/("baseline_mach."+ext),buf.getvalue())
    csvfile(out/"baseline_mach.csv", values, list(values[0]))
