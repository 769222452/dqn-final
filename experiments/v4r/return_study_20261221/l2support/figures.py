"""Matched empirical L2 support maps and frozen target distributions."""
from io import BytesIO
from pathlib import Path

import numpy as np

from return_study.records import put, require


INK = "#203D53"
MUTED = "#4D6373"
EXTENT = (1500, 2700, 1050, 1850)
SPLITS = (("fit", "训练拟合"), ("holdout", "内部验证"), ("development", "开发评价"))
BANDS = {"core": ("核心层", "o", "#245980", 19),
         "edge": ("边界层", "s", "#24857C", 23),
         "explore": ("探索层", "^", "#C1743E", 34)}
COUNT_COLORS = ("#B9CDDB", "#8FB1C6", "#5E90AD", "#376788", "#183E60")
SHARED = (("仅固定组", "#668EAE"), ("仅变构组", "#CB8A5A"), ("两组均有", "#226E68"))


def _check_grid(layer, n):
    f, m, union = (np.asarray(layer[k], dtype=float) for k in ("fixed", "morph", "union"))
    for g in (f, m, union):
        require(g.shape == (1200, 800) and np.isfinite(g).all()
                and (g == np.floor(g)).all() and g.min() >= 0 and g.max() <= n,
                "unexpected L2 field counts or axes")
    require((np.maximum(f, m) <= union).all() and (union <= f+m).all(), "bad support union")
    return f, m, union


def _axes(titles):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(14.4, 5.20))
    axs = fig.subplots(1, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=.061, right=.985, top=.893, bottom=.295, wspace=.092)
    for j, (ax, title) in enumerate(zip(axs, titles, strict=True)):
        ax.set_title(f"({chr(97+j)})   {title}", loc="left", fontsize=12.5,
                     pad=10, color=INK, weight="bold")
        ax.set_xlim(*EXTENT[:2])
        ax.set_ylim(*EXTENT[2:])
        ax.set_xticks(np.arange(1500, 2701, 300))
        ax.set_yticks(np.arange(1050, 1851, 200))
        ax.set_xlabel("目标航程 / km", fontsize=11.0, labelpad=5, color=INK)
        if not j:
            ax.set_ylabel("目标末速 / (m/s)", fontsize=11.0, labelpad=8, color=INK)
        ax.spines[:].set_linewidth(.78)
        ax.spines[:].set_color("#94A9B5")
        ax.tick_params(colors=MUTED, labelsize=10, length=3.2, width=.8)
        ax.grid(lw=.62, color="#E2EAF0")
        ax.set_axisbelow(True)
    return fig, axs


def _map(ax, z, colors):
    """Cells (i,j) are centered at (1500.5+i,1050.5+j); never smooth gaps."""
    from matplotlib.colors import ListedColormap
    palette = ListedColormap(["#FFFFFF00", *colors])
    ax.imshow(z.T, extent=EXTENT, origin="lower", interpolation="none", aspect="auto",
              cmap=palette, vmin=-.5, vmax=len(colors)+.5, zorder=1)


def _legend(fig, x, entries):
    fig.legend(handles=entries, loc="center", bbox_to_anchor=(x, .123),
               ncol=len(entries), frameon=False, fontsize=10.5, labelcolor=INK,
               columnspacing=1.45, handlelength=1.52, handleheight=.86,
               borderaxespad=0, handletextpad=.50)


def _domain(fixed, morph):
    from matplotlib.patches import Patch
    fig, axs = _axes(["固定构型", "允许变构", "两组支持范围对照"])
    for ax, data in zip(axs[:2], (fixed, morph), strict=True):
        _map(ax, np.digitize(data, [1, 2, 3, 6, 11]), COUNT_COLORS)
    # Group-wise coverage is existential. Overlap need not occur in the same field.
    flag = (fixed > 0).astype(np.uint8) + 2*(morph > 0).astype(np.uint8)
    _map(axs[2], flag, [c for _, c in SHARED])
    left = (axs[0].get_position().x0 + axs[1].get_position().x1)/2
    right = sum((axs[2].get_position().x0, axs[2].get_position().x1))/2
    _legend(fig, left, [Patch(facecolor=c, label=l) for c, l in
                        zip(COUNT_COLORS, ("1 场", "2 场", "3–5 场", "6–10 场", "≥11 场"), strict=True)])
    _legend(fig, right, [Patch(facecolor=c, label=l) for l, c in SHARED])
    fig.text(left, .037, "提供终点证据的 L2 扰动场数（共 60 场），不代表策略成功率",
             fontsize=10, color=MUTED, ha="center")
    fig.text(right, .037, "两组均有证据时，扰动场可不同", fontsize=10, color=MUTED, ha="center")
    return fig


def _panels(union, targets):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    rows = {k: [] for k, _ in SPLITS}
    coords = set()
    for r in targets:
        x, y = float(r["D_km"]), float(r["V_mps"])
        require(EXTENT[0] <= x <= EXTENT[1] and EXTENT[2] <= y <= EXTENT[3]
                and r["split"] in rows and r["band"] in BANDS, "invalid plotted target")
        require((x, y) not in coords, "use one row per distinct target")
        coords.add((x, y))
        rows[r["split"]].append((x, y, r["band"]))
    fig, axs = _axes([f"{label}    {len(rows[k])} 个目标" for k, label in SPLITS])
    bg = "#D4E1E9"
    for ax, group in zip(axs, rows.values(), strict=True):
        _map(ax, (union > 0).astype(np.uint8), [bg])
        for band, (_, marker, color, size) in BANDS.items():
            xy = np.array([(x, y) for x, y, b in group if b == band])
            if len(xy):
                ax.scatter(*xy.T, marker=marker, s=size, facecolor=color,
                           edgecolors="#FFFFFF", linewidth=.45, zorder=3)
    _legend(fig, .525, [Patch(facecolor=bg, label="固定或变构组有终点证据")] + [
        Line2D([], [], marker=sym, color=c, markersize=6.2, lw=0, label=l)
        for l, sym, c, _ in BANDS.values()])
    fig.text(.525, .037, "底图仅使用选样阶段的 40 个 L2 扰动场，每个符号对应一个不同的任务目标",
             fontsize=10, color=MUTED, ha="center")
    return fig


def draw(out, full, design, targets):
    """Write reproducible PNG and PDF pairs; never overwrite changed results."""
    import matplotlib as mpl
    from matplotlib import font_manager

    f, m, _ = _check_grid(full, 60)
    _, _, union = _check_grid(design, 40)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                             "PingFang SC", "SimHei") if f in fonts), None)
    require(font, "Chinese font required for L2 support figures")
    with mpl.rc_context({"font.family": font, "pdf.fonttype": 42}):
        for name, fig in (("domain", _domain(f, m)), ("panels", _panels(union, targets))):
            for ext in ("pdf", "png"):
                buf = BytesIO()
                fig.savefig(buf, format=ext, dpi=300,
                            metadata={"CreationDate": None} if ext == "pdf" else {})
                put(Path(out)/(name+"."+ext), buf.getvalue())
            fig.clear()
