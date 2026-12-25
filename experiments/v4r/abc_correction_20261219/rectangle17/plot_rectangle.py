"""Plot audited 26 x 25 terminal-target cells, with no interpolation or extrapolation.

    python plot_rectangle.py path/to/tiles.csv

Both figure versions are saved next to the CSV. The primary figure is colour-only.
"""
import argparse
import csv
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as colors
from matplotlib import font_manager, pyplot as plt, ticker
from matplotlib.patches import Rectangle
import numpy as np


X, Y = range(-9, 17), range(-6, 19)
N = 100
X0, Y0, DX, DY = 2187.5, 1325., 12.5, 25.
X_EDGES = X0 + DX*np.arange(X.start, X.stop+1)
Y_EDGES = Y0 + DY*np.arange(Y.start, Y.stop+1)
REQUIRED = frozenset(("tile", "x", "y", "n", "hits", "physical", "failed"))
INK = "#1C354A"
CMAP = colors.LinearSegmentedColormap.from_list(
    "teal", ["#F5F1E7", "#DFE6DB", "#B3D4CC", "#7FB8B5",
             "#52969F", "#356E88", "#224F70", "#183251"], N=1001)
NORM = colors.Normalize(0, 100)
OLD = (2187.5, 2312.5, 1325., 1575.)
CORE = (2225., 2275., 1400., 1500.)
CORNER = (2187.5, 2225., 1500., 1575.)
OUTLINES = (("原采样范围", OLD, "#506476", (0, (4, 3))),
            ("中心区", CORE, "#112C4A", "-"),
            ("左上九格", CORNER, "#A64726", "-"))


def parse_count(row, field, lineno):
    val = row[field]
    if not re.fullmatch(r"-?(0|[1-9][0-9]*)", val):
        raise ValueError(f"Row {lineno}, {field} must be an integer: {val!r}")
    return int(val)


def read_tiles(path):
    grid = np.full((len(Y), len(X)), -1, dtype=int)
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        fields = rows.fieldnames or []
        if not REQUIRED.issubset(fields) or len(fields) != len(set(fields)):
            raise ValueError(f"Missing or duplicate columns, expected at least {sorted(REQUIRED)}")
        for row in rows:
            line = rows.line_num
            if None in row or None in row.values():
                raise ValueError(f"Malformed CSV row {line}")
            i, j, n, hits, physical, failed = (
                parse_count(row, field, line) for field in ("x", "y", "n", "hits", "physical", "failed"))
            tile = row["tile"]
            if i not in X or j not in Y or tile != f"x{i}y{j}":
                raise ValueError(f"Row {line}: mismatched or out-of-domain cell {tile!r}, {i}, {j}")
            if (i, j) in seen:
                raise ValueError(f"Duplicate cell {tile}")
            if not (n == N and 0 <= hits <= n and 0 <= physical <= failed <= n-hits):
                raise ValueError(f"Invalid outcomes {tile}: {n}, {hits}, {physical}, {failed}")
            grid[j-Y.start, i-X.start] = hits
            seen.add((i, j))
    missing = {(i,j) for i in X for j in Y} - seen
    if missing:
        raise ValueError(f"{len(missing)} unreported cells, including {sorted(missing)[:5]}")
    return grid


def setup():
    for f in ("msyh.ttc", "msyhbd.ttc"):
        p = Path("C:/Windows/Fonts") / f
        if p.is_file():
            font_manager.fontManager.addfont(p)
    names = {x.name for x in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei")
                 if f in names), None)
    if font is None:
        raise RuntimeError("Chinese font not found")
    plt.rcParams.update({"font.family": font, "font.size": 11, "axes.unicode_minus": False,
                         "pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "open100"})


def axes_and_grid(ax, hits, detail):
    # One flat face per observed cell. Maintain physical units and a fixed colour scale.
    mesh = ax.pcolormesh(X_EDGES, Y_EDGES, 100*hits/N, cmap=CMAP, norm=NORM,
                         shading="flat", antialiased=False, edgecolors="none", linewidth=0)
    ax.set_xlim(X_EDGES[0], X_EDGES[-1])
    ax.set_ylim(Y_EDGES[0], Y_EDGES[-1])
    ax.set_xticks(np.arange(2075, 2401, 25))
    ax.set_yticks([1175, *range(1200, 1801, 50)])
    ax.set_xlabel("目标航程 / km", fontsize=13, color=INK, labelpad=10)
    ax.set_ylabel("目标末速 / (m/s)", fontsize=13, color=INK, labelpad=10)
    ax.tick_params(length=3.5, pad=5, width=.8, colors=INK, labelsize=10.5)
    for sp in ax.spines.values():
        sp.set_color("#788795")
        sp.set_linewidth(.7)
    if detail:
        for x in X_EDGES[1:-1]:
            ax.axvline(x, lw=.45, color="white", alpha=.85)
        for y in Y_EDGES[1:-1]:
            ax.axhline(y, lw=.45, color="white", alpha=.85)
        for (j,i), h in np.ndenumerate(hits):
            col = "white" if h >= 64 else "#172F42"
            ax.text(X_EDGES[i]+DX/2, Y_EDGES[j]+DY/2, str(h), color=col,
                    ha="center", va="center", fontsize=9.5)
        for _, (x1,x2,y1,y2), c, ls in OUTLINES:
            for edge, lw in [("white", 3.4), (c, 1.8)]:
                ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,edgecolor=edge,
                                       facecolor="none",lw=lw,ls=ls))
    return mesh


def region_mask(bounds):
    x1,x2,y1,y2 = bounds
    # Compare cell edges so that a cell on a shared boundary is counted exactly once.
    a = (X_EDGES[:-1]>=x1)&(X_EDGES[1:]<=x2)
    b = (Y_EDGES[:-1]>=y1)&(Y_EDGES[1:]<=y2)
    return b[:, None]&a[None, :]


def side_panel(fig, mesh, hits):
    box = fig.add_axes([.745,.095,.24,.86])
    box.set_axis_off()
    def text(x,y,s,size=11,bold=False,ha="left"):
        box.text(x,y,s,fontsize=size,fontweight="bold" if bold else "normal",ha=ha,
                 va="center",color=INK,transform=box.transAxes)
    def line(y):
        box.plot([0,.995],[y,y],transform=box.transAxes,color="#BBCCD6",lw=.8)
    text(0,.954,"分格命中率",17,True)
    cax = box.inset_axes([.036,.855,.91,.034])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=np.arange(0,101,20),
                      format=ticker.PercentFormatter(xmax=100, decimals=0))
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10,length=2.5,pad=5,colors=INK)
    text(0,.749,"格内数字为命中率（%）")
    text(0,.692,"每格 100 例，单格 12.5 km × 25 m/s")
    line(.633)
    text(0,.58,"区域",11,True)
    text(.714,.58,"命中 / 总例数",11,True,"right")
    text(.992,.58,"命中率",11,True,"right")
    def metric(y,label,mask):
        numerator, denominator = int(hits[mask].sum()), N*int(mask.sum())
        text(0,y,label,10.8)
        text(.714,y,f"{numerator:,} / {denominator:,}",10.8,ha="right")
        text(.992,y,f"{numerator/denominator:.1%}",11,True,"right")
    old = region_mask(OLD)
    metric(.505,"全区",np.ones_like(old))
    metric(.436,"原范围内",old)
    metric(.367,"原范围外",~old)
    line(.308)
    text(0,.25,"原范围内的两个子区",11.5,True)
    for y,(label,bounds,edge,ls) in zip((.177,.109),OUTLINES[1:],strict=True):
        box.add_patch(Rectangle((.003,y-.015),.05,.03,transform=box.transAxes,
                                edgecolor=edge,facecolor="none",lw=1.6,ls=ls))
        text(.077,y,label,10.8)
        h=region_mask(bounds)
        num,den=int(hits[h].sum()),N*int(h.sum())
        text(.714,y,f"{num:,} / {den:,}",10.8,ha="right")
        text(.992,y,f"{num/den:.1%}",11,True,"right")
    box.plot([.002,.12],[.023,.023],color=OUTLINES[0][2],ls=OUTLINES[0][3],lw=1.5,
             transform=box.transAxes)
    text(.154,.023,"原采样范围",10.8)


def draw(path, hits, detail):
    fig = plt.figure(figsize=(16.,10.2) if detail else (12.,8.8))
    ax = fig.add_axes([.061,.092,.65,.875] if detail else [.092,.107,.782,.85])
    mesh = axes_and_grid(ax,hits,detail)
    if detail:
        side_panel(fig,mesh,hits)
    else:
        ax_cb = fig.add_axes([.903,.107,.021,.85])
        cb = fig.colorbar(mesh,cax=ax_cb,ticks=np.arange(0,101,20))
        cb.set_label("命中率 / %",color=INK,fontsize=12,labelpad=10)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=INK,length=3,pad=4,labelsize=10.5)
    stem="rectangle_detail" if detail else "rectangle"
    for suffix in ("png","pdf","svg"):
        fig.savefig(path/(stem+"."+suffix), dpi=235, bbox_inches="tight", pad_inches=.17,
                    facecolor="white")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv",type=Path)
    source=parser.parse_args().csv.resolve(strict=True)
    hits=read_tiles(source)
    setup()
    draw(source.parent,hits,False)
    draw(source.parent,hits,True)
    print(f"{hits.size} cells, {int(hits.sum())}/{hits.size*N} hits, written to {source.parent}")


if __name__=="__main__":
    main()
