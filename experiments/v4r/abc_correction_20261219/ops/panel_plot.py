"""Render development and training coordinates from a sealed preparation file only."""

import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D


def draw(source, folder, font):
    d = json.loads((source / "cohorts.json").read_bytes())
    assert d["manifest"]["plan"]["profile"] == "full"
    assert d["manifest"]["test_access"] is False
    rows = (d["train"][0][:600], d["dev"])
    assert len(rows[0]) == 600 and len(rows[1]) == 800
    path = Path(font) if font else Path("C:/Windows/Fonts/msyh.ttc")

    def f(size):
        return (
            FontProperties(fname=str(path), size=size)
            if path.is_file()
            else FontProperties(family="Noto Sans CJK SC", size=size)
        )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.95), sharey=True)
    fig.subplots_adjust(left=0.084, right=0.985, top=0.795, bottom=0.195, wspace=0.105)
    colors = dict(A="#447DA9", B="#B78343", C="#98A9BA", M="#037F76", F="#447DA9")
    symbols = dict(A="o", B="^", C="x", M="o", F="o")
    for ax, records, heading in zip(
        axes, rows, ["随机初始化训练 · 600 个拟合目标", "历史 v8 开发集 · 800 个对照目标"]
    ):
        counts = Counter(z["support_band"] for z in records)
        handles = []
        for k in ("C", "B", "A", "F", "M"):
            if not counts[k]:
                continue
            block = np.array(
                [
                    [z["target"][name] for name in ("range_km", "speed_mps")]
                    for z in records
                    if z["support_band"] == k
                ]
            )
            ax.scatter(
                *block.T,
                marker=symbols[k],
                c=colors[k],
                alpha=0.78,
                s=14,
                linewidths=0.65 if k == "C" else 0,
                zorder=3,
            )
            handles.append(
                Line2D(
                    [],
                    [],
                    marker=symbols[k],
                    linestyle="None",
                    color=colors[k],
                    markersize=5,
                    label=f"{k}   {counts[k]}",
                )
            )
        ax.set(
            xlim=(1485, 2715),
            ylim=(1035, 1865),
            xticks=range(1500, 2701, 200),
            yticks=range(1050, 1851, 100),
        )
        ax.grid(color="#E4EAF0", linewidth=0.65, axis="both", zorder=0)
        ax.tick_params(labelsize=9, color="#94A8B9", labelcolor="#2B4459")
        ax.spines[["right", "top"]].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#91A5B5")
        ax.legend(
            handles=handles[::-1],
            loc="lower center",
            bbox_to_anchor=(0.5, 1.012),
            ncols=len(handles),
            frameon=False,
            handletextpad=0.2,
            columnspacing=1.0,
            prop=f(10),
        )
        ax.set_title(heading, pad=42, color="#1D3F5F", fontproperties=f(14))
        ax.set_xlabel("目标航程 / km", fontproperties=f(11))
    axes[0].set_ylabel("目标末速 / (m/s)", fontproperties=f(11))
    fig.text(
        0.053,
        0.042,
        "M 为历史变构经验凸包内、固定经验凸包外的目标。A、B、C 按参考场景数量分层。图中各点均为任务目标。",
        color="#48637B",
        fontproperties=f(10),
    )
    for ext in ["png", "pdf"]:
        fig.savefig(folder / f"targets.{ext}", dpi=200)
    fig.savefig(folder / "preview.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prepared", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--font")
    a = p.parse_args()
    draw(a.prepared, a.folder, a.font)
