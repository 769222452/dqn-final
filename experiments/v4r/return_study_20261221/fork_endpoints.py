"""Descriptive examples from the targeted panel. Never use a refused endpoint as an observation."""
from io import BytesIO
import run
from energy_compare import COMPLETE
from fork_summary import ARMS, TIMES
from return_study.records import put, require


def examples(rows, out):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    from matplotlib import font_manager

    # Illustrations, not a sampling rule. The full 8 x 2 x 6 matrix is always reported.
    fields = ("43960000", "43960002")
    selected = [r for r in rows if r["target_id"] == "fork_goal_1"
                and r["scenario_id"].removeprefix("L2_") in fields]
    require(len(selected) == 24, "missing example")
    index = {(z["scenario_id"].removeprefix("L2_"), z["t"], z["arm"]):z for z in selected}
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                             "PingFang SC", "SimHei") if f in fonts)
    ink = "#193D55"
    grey = "#527084"
    green = "#117668"
    rust = "#AE5529"
    with mpl.rc_context({"font.family":font, "pdf.fonttype":42, "axes.unicode_minus":False}):
        fig = Figure(figsize=(11.2, 5.7))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 11.2)
        ax.set_ylim(5.70, 0)
        ax.set_axis_off()
        def text(x, y, msg, color=ink, size=10, align="center", bold=False):
            ax.text(x, y, msg, fontsize=size, color=color, ha=align, va="center",
                    fontweight="bold" if bold else "normal")
        for j, field in enumerate(fields):
            ox = j*5.55
            text(ox+.20,.23,"扰动场 "+field, size=12, bold=True, align="left")
            ax.plot([ox+.2, ox+5.43],[.435]*2,color="#94ACBD",lw=.8)
            for k, t in enumerate(TIMES):
                left = ox+1.19+2.23*k
                text(left+.955,.66,str(t)+" s 开始",size=10, bold=True)
                for i, (name, label) in enumerate(ARMS.items()):
                    c = index[field,t,name]
                    y = 1.18+i*.69
                    if k == 0:
                        text(ox+.20, y, label, grey, 9.5, "left")
                    if c["failure_category"] not in COMPLETE:
                        text(left+.955,y,"认证拒绝" if c["failure_category"]=="CERTIFICATION_REJECTED"
                             else "未飞完",rust,9)
                        continue
                    for u, (key, tol) in enumerate((("dD_km",5.), ("dV_mps",25.))):
                        x = left+.45+u*1.01
                        val = c[key]
                        ok = abs(val) <= tol
                        ax.add_patch(Rectangle((x-.467,y-.285),.934,.57,
                            fc="#E3F1ED" if ok else "#FAE9DF",ec="none"))
                        text(x,y,f"{val:+.2f}",green if ok else rust,10.3,bold=not ok)
                text(left+.45,5.08,"航程 / km",grey,9.25)
                text(left+1.46,5.08,"末速 / (m/s)",grey,9.25)
        ax.plot([5.61,5.61],[.15,5.18],lw=.8,color="#D8E2E6")
        text(5.60,5.48,"实际值减目标值       绿色为容差内，橙色为超差       航程容差 ±5 km，末速容差 ±25 m/s",grey,10)
        for ext in ("pdf", "png"):
            buf = BytesIO()
            fig.savefig(buf, format=ext, dpi=300, metadata={"CreationDate": None} if ext == "pdf" else {})
            put(out/("endpoint_examples."+ext),buf.getvalue())
