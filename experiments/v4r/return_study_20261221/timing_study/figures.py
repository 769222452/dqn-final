"""Offline plots for the frozen timing/1 design. No solver or flight imports."""
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


STARTS = (192, 384, 576)
ARMS = ((0, 0), (-1, 12), (1, 12), (-1, 48), (1, 48))
INK, MUTED, RULE = "#1e3040", "#516575", "#bdcbd3"
BLUE, RED = "#12597a", "#ad421d"


def _outcome(row):
    if not row:
        return "缺测"
    return {"COMPLETED_HIT": "命中", "COMPLETED_MISS": "未命中"}.get(
        row["failure_category"], "未完成")


def _label(case):
    return f'{case["scenario"]["seed"]} / {case["slot"]}'


def _groups(ax, cases):
    for i in range(1, len(cases)):
        if cases[i]["scenario_id"] != cases[i-1]["scenario_id"]:
            ax.axhline(i - .5, color=RULE, lw=1.1)


def _returns(cases, parents, branches):
    columns = [(t, d, length) for t in STARTS for d, length in ARMS]
    grid = [[branches.get((c["case_id"], *col)) for col in columns] for c in cases]
    values = np.array([[r["delta_return"] if r else np.nan for r in row]
                       for row in grid], dtype=float)
    observed = values[np.isfinite(values)]
    limit = max(abs(observed), default=0.)
    scale = Normalize(-limit, limit) if limit else Normalize(-1., 1.)
    colors = LinearSegmentedColormap.from_list(
        "returns", ["#943916", "#f0b698", "#fafbfb", "#9fd5cd", "#00635d"], N=257)
    colors.set_bad("#e3e8ec")
    fig = Figure(figsize=(13, 2.15 + .55 * len(cases)))
    ax = fig.add_axes([.176, .22, .81, .63])
    ax.pcolormesh(np.arange(len(columns)+1)-.5, np.arange(len(cases)+1)-.5,
                  values, cmap=colors, norm=scale, edgecolors="white", lw=1.)
    ax.invert_yaxis()
    ax.set_frame_on(False)
    ax.set_yticks([])
    col = (-.145, -.079, -.032)
    for x, label in zip(col, ("场景种子 / 目标号", "区域", "原结果")):
        ax.text(x, 1.05, label, transform=ax.transAxes, ha="center", fontsize=9, color=MUTED)
    for i, c in enumerate(cases):
        for x, label in zip(col, (_label(c), c["area"], _outcome(parents.get(c["case_id"])))):
            ax.text(x, i, label, transform=ax.get_yaxis_transform(), ha="center", va="center")
    ax.set_xticks(range(len(columns)), [
        f"{d:+d} 档\n{length} s".replace("-", "−") if d else "原动作"
        for _, d, length in columns])
    ax.tick_params(length=0, pad=6, labeltop=True, labelbottom=False)
    for j, t in enumerate(STARTS):
        if j:
            ax.axvline(j*len(ARMS)-.5, color=INK, lw=1.1)
        ax.text((j+.5)/len(STARTS), 1.135, f"干预起点  {t} s",
                transform=ax.transAxes, ha="center", fontsize=11)
    _groups(ax, cases)
    for i, row in enumerate(grid):
        for j, r in enumerate(row):
            v = values[i, j]
            label, color = "—", MUTED
            if math.isfinite(v):
                label = "0" if v == 0 else f"{v:+.2g}".replace("-", "−")
                if r["hit"] != r["baseline_hit"]:
                    label += "\n救回" if r["hit"] else "\n损失"
                color = "white" if abs(v) > .77 * limit else INK
            ax.text(j, i, label, color=color, ha="center", va="center",
                    fontsize=8 if len(label.splitlines()[0]) > 6 else 9.5)
    if limit:
        bar = fig.colorbar(mpl.cm.ScalarMappable(norm=scale, cmap=colors),
                           cax=fig.add_axes([.176, .135, .34, .022]),
                           orientation="horizontal", ticks=[-limit, 0, limit], format="%.3g")
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=2, labelsize=9)
    fig.text(.55, .133, "回报差 ΔG = 续飞回报 − 原策略回报", fontsize=10.5)
    fig.text(.176, .025, "救回表示原策略未能命中、干预后命中，损失表示原策略命中、干预后未能命中。"
             "灰格中的横线表示未测。档位变化及持续时间均为请求值。", color=MUTED)
    return fig


def _margin_text(x):
    if x is None:
        return "—"
    fmt = "+.2g" if 0 < abs(x) < .0001 else "+.5f"
    return "0" if x == 0 else format(x, fmt).replace("-", "−")


def _mach(cases, parents):
    fig = Figure(figsize=(11.8, 1.8 + .345*len(cases)))
    ax = fig.add_axes([.153, .148, .44, .745])
    ax.set_yticks(range(len(cases)), [_label(c) for c in cases])
    ax.set_ylim(len(cases)-.5, -.5)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.tick_params(axis="x", color=RULE)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_xlabel("马赫数下限裕度  M − 3.5", labelpad=6)
    ax.grid(axis="x", color="#e5ebef", lw=.7)
    ax.axvline(0, color=INK, lw=1.1, ls="--")
    ax.margins(x=.07)
    _groups(ax, cases)
    truth = dict(marker="D", ms=5, color=RED, linestyle="none")
    nominal = dict(marker="o", ms=9, color=BLUE, mfc="white", mew=1.5, linestyle="none")
    ax.legend([Line2D([], [], **truth), Line2D([], [], **nominal)],
              ["已执行步中的真实最低裕度", "对应同一步的名义裕度"],
              frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.01),
              handletextpad=.3, columnspacing=1.3)
    ax.text(-.025, 1.03, "场景种子 / 目标号", transform=ax.transAxes, ha="right")
    col = (1.13, 1.36, 1.57, 1.78)
    for x, label in zip(col, ("真实裕度", "名义裕度", "步起点 / s", "任务结果")):
        ax.text(x, 1.03, label, transform=ax.transAxes, ha="center")
    for i, case in enumerate(cases):
        row = parents.get(case["case_id"], {})
        a, b = row.get("truth_min"), row.get("nominal_at_truth_step")
        step = row.get("truth_step_s")
        if a is not None and b is not None:
            ax.plot([a, b], [i, i], color=MUTED, lw=1.3)
        if b is not None:
            ax.plot(b, i, **nominal)
        if a is not None:
            ax.plot(a, i, **truth)
        status = _outcome(row)
        labels = (_margin_text(a), _margin_text(b),
                  f"{step:g}" if step is not None else "—", status)
        for x, label in zip(col, labels):
            ax.text(x, i, label, transform=ax.get_yaxis_transform(),
                    ha="center", va="center", fontsize=9.5,
                    color=RED if label == "未完成" else INK)
    fig.text(.04, .025, "虚线为马赫数下限。步起点对应真实裕度最低的 3 s 执行步。"
             "未完成任务只统计已执行部分，横线表示无观测值。", color=MUTED)
    return fig


def draw(folder, rows, cases):
    """Write two PNG/PDF pairs from verified ledger rows in protocol case order."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    parents = {r["case_id"]: r for r in rows if r["t"] is None}
    branches = {(r["case_id"], r["t"], r["direction"], r["length"]): r
                for r in rows if r["t"] is not None}
    installed = {f.name for f in font_manager.fontManager.ttflist}
    fonts = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "SimHei")
    font = next((name for name in fonts if name in installed), None)
    if not font:
        raise RuntimeError("Install a Chinese font, e.g. Noto Sans CJK SC")
    with mpl.rc_context({"font.family": font, "font.size": 10, "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK}):
        plots = [
            ("timing_returns", _returns([c for c in cases if c["split"] == "fit"], parents, branches)),
            ("low_mach", _mach([c for c in cases if c["split"] == "low"], parents)),
        ]
        for stem, fig in plots:
            for ext in ("png", "pdf"):
                fig.savefig(folder / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.13)
