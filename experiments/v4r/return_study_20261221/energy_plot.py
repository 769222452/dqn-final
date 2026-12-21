"""Two-stage energy study paired outcomes. Columns are tasks, grouped by L2 field.

The target slot follows the experiment case ID, not the last number of the
historical target ID. No data are loaded and no flight modules are imported.
"""
from collections import defaultdict
from io import BytesIO
from math import isfinite
from pathlib import Path

from energy_compare import compare
from return_study.records import put, require


PANELS = (
    ("fit", "(a)  交叉诊断", 2, 4, ("base", "brake", "joint", "bounded")),
    ("low", "(b)  低末速", 4, 4, ("base", "joint", "bounded")),
    ("edge", "(c)  末速下沿", 4, 1, ("base", "margin", "joint", "bounded")),
    ("fresh", "(d)  新扰动与目标", 5, 2, ("base", "joint", "bounded")),
)
ARMS = {"base": "原策略 v12", "brake": "仅限制制动", "margin": "仅加马赫裕度", "joint": "联合调节 V1", "bounded": "限幅调节 V2"}
INK, MUTED = "#213D50", "#486475"
STYLES = {
    "COMPLETED_HIT": ("命中", "#397C78", "#FFFFFF", "o"),
    "COMPLETED_MISS": ("飞完未命中", "#DEE9F0", "#426481", "o"),
    "CERTIFICATION_REJECTED": ("认证拒绝", "#F1E2CD", "#96622F", "^"),
    "PHYSICAL_CONSTRAINT_VIOLATION": ("物理越限", "#AC513C", "#FFFFFF", "X"),
    "EXECUTION_REJECTED": ("执行拒绝", "#E8E4F1", "#725989", "D"),
    "AERODYNAMIC_MODEL_DOMAIN_EXIT": ("气动模型域退出", "#DBE0E4", "#465260", "s"),
}


def _matrix(rows):
    counts = {(r["panel"], r["arm"]): r for r in compare(rows)}
    require(set(counts) == {(panel, arm) for panel, _, _, _, arms in PANELS for arm in arms},
            "expected all panels and controls")
    matrix = defaultdict(dict)
    targets = {}
    for r in rows:
        sid = str(r["scenario_id"]).removeprefix("L2_")
        slot = int(r["case_id"].rsplit("_", 1)[1])
        key = (r["panel"], slot)
        goal = (r["target_id"], r["goal_km"], r["goal_mps"])
        require(all(isfinite(v) for v in goal[1:]) and goal == targets.setdefault(key, goal),
                "inconsistent target across L2 fields or arms")
        col = (sid, slot)
        block = matrix[r["panel"], r["arm"]]
        require(col not in block, "duplicate panel cell")
        block[col] = r["failure_category"]
    for panel, _, fields, width, arms in PANELS:
        ids = {sid for sid, _ in matrix[panel, "base"]}
        design = {(sid, k) for sid in ids for k in range(width)}
        require(len(ids) == fields and all(matrix[panel, a].keys() == design for a in arms),
                "missing or unexpected energy-v1 task")
    return counts, matrix


def _chart(rows):
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    counts, grid = _matrix(rows)
    fig = Figure(figsize=(12.0, 9.94))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 12)
    ax.set_ylim(9.94, 0)
    ax.set_axis_off()

    def label(x, y, text, *, align="center", size=10, color=INK, bold=False):
        ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color,
                fontweight="bold" if bold else "normal")

    def tile(x, y, width, height, category):
        _, face, color, marker = STYLES[category]
        ax.add_patch(Rectangle((x-width/2, y-height/2), width, height, fc=face, ec="none"))
        ax.scatter(x, y, s=46, marker=marker, linewidths=1.3, edgecolors=color,
                   facecolors="none" if category == "COMPLETED_MISS" else color)

    left, right = 1.85, 9.53
    summary = (10.17, 11.01, 11.65)
    y = .25
    for panel, title, fields, width, arms in PANELS:
        label(.16, y, title, align="left", size=11.4, bold=True)
        label(left-.16, y+.31, "目标编号", color=MUTED, align="right", size=9.2)
        for x, text in zip(summary, ("命中数", "救回", "损失")):
            label(x, y+.31, text, size=9.2, color=MUTED)
        span = (right-left) / fields
        ids = sorted({sid for sid, _ in grid[panel, "base"]})
        for j, sid in enumerate(ids):
            x0 = left+j*span+.04
            dx = (span-.08)/width
            label(x0+dx*width/2, y, f"L2  {sid}", size=10)
            ax.plot([x0, x0+dx*width], [y+.16, y+.16], lw=1.0, color="#A5BAC6")
            for k in range(width):
                x = x0+(k+.5)*dx
                label(x, y+.31, str(k), size=9.2, color=MUTED)
                for i, arm in enumerate(arms):
                    tile(x, y+.64+.36*i, dx-.018, .337, grid[panel, arm][sid, k])
        for i, arm in enumerate(arms):
            a = counts[panel, arm]
            cy = y+.64+.36*i
            label(left-.16, cy, ARMS[arm], align="right")
            label(summary[0], cy, f'{a["hits"]} / {a["n"]}', bold=True)
            for x, key in zip(summary[1:], ("gains", "losses")):
                label(x, cy, "—" if arm == "base" else str(a[key]), color=MUTED)
        y += .64+.36*len(arms)+.42
    legend = [k for k in STYLES if k in {r["failure_category"] for r in rows}
              or k not in ("EXECUTION_REJECTED", "AERODYNAMIC_MODEL_DOMAIN_EXIT")]
    pitch = min(2.12, 11.65/len(legend))
    for i, cat in enumerate(legend):
        x = 6+(i-len(legend)/2+.16)*pitch
        tile(x, 9.61, .31, .26, cat)
        label(x+.23, 9.61, STYLES[cat][0], align="left", size=10)
    return fig


def render(rows, folder):
    """Export a PNG/PDF pair from the complete, checked 126-row pilot."""
    import matplotlib as mpl
    from matplotlib import font_manager

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    choices = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "SimHei")
    font = next((f for f in choices if f in fonts), None)
    require(font, "install a Chinese font before rendering")
    with mpl.rc_context({"font.family": font, "pdf.fonttype": 42}):
        fig = _chart(rows)
        for ext in ("png", "pdf"):
            image = BytesIO()
            options = {"metadata":{"CreationDate": None}} if ext == "pdf" else {}
            fig.savefig(image, format=ext, dpi=300, **options)
            put(Path(folder) / ("paired_outcomes."+ext), image.getvalue())
