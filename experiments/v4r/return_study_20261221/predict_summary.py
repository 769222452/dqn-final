"""Matched predictive-control diagnostic. No simulator, policy or run imports.

Call summarize(rows, out) on validated energy_run.row dictionaries. The caller
checks the receipt files against the frozen job list, including total fields.
This layer checks the identities and scientific outcomes inside those rows.
For each comparison, signed changes are arm minus reference. Bootstrap units
are complete L2 fields, not individual target/arm records.
"""
from collections import defaultdict
from io import BytesIO
import math
from pathlib import Path
import re
from statistics import fmean

from energy_compare import COMPLETE, REFUSAL, VIOLATION, _summarize
from energy_plot import STYLES, INK, MUTED
from return_study.diagnose import csvfile
from return_study.records import put, require

ARMS = {"base": "原策略 v12", "bounded": "限幅调节 V2", "predict": "预测调节"}
PANELS = {"blind": "新扰动", "edge": "历史下沿", "fit": "历史交叉", "low": "历史低末速"}
BLIND = tuple(f"blind_goal_{k}" for k in range(4))
CONTRASTS = (("bounded", "base"), ("predict", "base"), ("predict", "bounded"))
REASONS = {COMPLETE[0]: "END", COMPLETE[1]: "END", REFUSAL: "NOT_CERTIFIED",
           VIOLATION: "TRUTH_VIOLATION", "EXECUTION_REJECTED": "EXECUTION_REFUSED",
           "AERODYNAMIC_MODEL_DOMAIN_EXIT": "OUT_OF_DOMAIN"}


def _finite(v):
    return type(v) in (int, float) and math.isfinite(v)


def _validate(r):
    require(isinstance(r, dict) and r.get("arm") in ARMS and r.get("panel") in PANELS,
            "unknown arm or panel")
    for k in ("case_id", "scenario_id", "target_id"):
        v = r.get(k)
        require(isinstance(v, str) and v and v.strip() == v, f"invalid {k}")
    require(isinstance(r.get("receipt"), str) and re.fullmatch("[0-9a-f]{64}", r["receipt"]),
            "invalid receipt")
    for k in ("goal_km", "goal_mps", "G", "dD_km", "dV_mps", "range_km", "V_end",
              "min_margin", "wall_s", "t_end"):
        require(_finite(r.get(k)), f"missing or nonfinite {k}")
    for k in ("n_switches", "oracle_attempts", "oracle_accepted", "blocked", "n_committed"):
        require(type(r.get(k)) is int and r[k] >= 0, f"invalid {k}")
    require(r["oracle_accepted"] <= r["oracle_attempts"], "OCP count contradiction")
    require(r["arm"] != "base" or r["blocked"] == 0, "extra filtering on base")
    require(r["wall_s"] >= 0 and 3*r["n_committed"] == r["t_end"] <= 1200,
            "execution clock contradiction")
    for value, goal, error in (("range_km", "goal_km", "dD_km"), ("V_end", "goal_mps", "dV_mps")):
        require(r[goal] > 0 and math.isclose(r[value]-r[goal], r[error], rel_tol=0, abs_tol=1e-9),
                f"contradictory {error}")
    cat = r.get("failure_category")
    reason = r.get("reason")
    require(cat in REASONS and isinstance(reason, str) and reason.split(":")[0] == REASONS[cat]
            and reason not in ("OUT_OF_DOMAIN:ValueError", "OUT_OF_DOMAIN:FloatingPointError"),
            "unexpected failure or inconsistent reason")
    require(r.get("hit") is (cat == COMPLETE[0]), "hit and category disagree")
    require((r["min_margin"] < -1e-7) == (cat == VIOLATION), "physical outcome contradiction")
    require("truth_min" in r and "truth_violation" in r, "missing Mach evidence")
    m = r["truth_min"]
    if r["n_committed"]:
        require(_finite(m) and r["truth_violation"] is (m < -1e-7)
                and (m >= -1e-7 or cat == VIOLATION), "Mach outcome contradiction")
    else:
        require(m is None and r["truth_violation"] is None, "unflown Mach evidence")
    # Recompute the frozen log-tolerance score. A failure is scored even if
    # its intermediate distance and speed happen to meet the terminal goal.
    score = -4.
    if cat in COMPLETE:
        d, v = r["dD_km"], r["dV_mps"]
        require(r["t_end"] == 1200 and r["hit"] == (abs(d) <= 5 and abs(v) <= 25),
                "terminal tolerance contradiction")
        score = 1. if r["hit"] else -min(.5*math.log2(math.hypot(d/5, v/25)), 3.)
    require(math.isclose(r["G"], score, abs_tol=1e-12, rel_tol=0), "reward contradiction")


def _index(rows):
    require(isinstance(rows, list) and rows, "empty paired study")
    receipts, cases, scenarios, targets = set(), {}, {}, {}
    panels = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        _validate(r)
        panel, sid, tid, cid = (r[k] for k in ("panel", "scenario_id", "target_id", "case_id"))
        require(r["receipt"] not in receipts, "duplicate receipt")
        receipts.add(r["receipt"])
        require(scenarios.setdefault(sid, panel) == panel, "L2 field reused across panels")
        require(cases.setdefault(cid, (panel, sid, tid)) == (panel, sid, tid), "unpaired case_id")
        goal = r["goal_km"], r["goal_mps"]
        require(targets.setdefault((panel, tid), goal) == goal, "inconsistent target coordinates")
        cell = panels[panel][sid, tid]
        require(r["arm"] not in cell, "duplicate field/target/arm")
        if cell:
            require(next(iter(cell.values()))["case_id"] == cid, "case identity differs by arm")
        cell[r["arm"]] = r
    for panel, cells in panels.items():
        require(all(c.keys() == ARMS.keys() for c in cells.values()), "missing arm")
        if panel == "blind":
            fields = {sid for sid, _ in cells}
            require(cells.keys() == {(sid, tid) for sid in fields for tid in BLIND},
                    "blind panel needs four fixed targets per field")
            require(len({targets[panel, tid] for tid in BLIND}) == 4, "duplicated blind goal")
    return panels


def _contrast(panel, tid, cells, arm, ref):
    a = {c[arm]["case_id"]: c[arm] for c in cells}
    b = {c[ref]["case_id"]: c[ref] for c in cells}
    # Shared paired estimator includes hit-rate and mean-return intervals
    # from 4096 resamples with seed 20261221, when >=5 fields are available.
    s = _summarize(panel, arm, a, b)
    first = next(iter(a.values()))
    result = dict(panel=panel, target_id=tid, goal_km=first["goal_km"] if tid else None,
                  goal_mps=first["goal_mps"] if tid else None, arm=arm, reference=ref)
    result.update(s)
    categories = {COMPLETE[0]: "hits", COMPLETE[1]: "completed_misses",
                  REFUSAL: "certification_refusal", VIOLATION: "violation",
                  "EXECUTION_REJECTED": "execution_refusal",
                  "AERODYNAMIC_MODEL_DOMAIN_EXIT": "domain_exit"}
    for cat, name in categories.items():
        result["reference_" + name] = sum(x["failure_category"] == cat for x in b.values())
    result["reference_hit_rate"] = result["reference_hits"]/len(b)
    result["reference_mean_G"] = fmean(x["G"] for x in b.values())
    both = [cid for cid in sorted(a) if a[cid]["failure_category"] in COMPLETE
            and b[cid]["failure_category"] in COMPLETE]
    for k in ("dD_km", "dV_mps"):
        for label, side in (("paired_abs_", a), ("reference_paired_abs_", b)):
            result[label+k] = fmean(abs(side[cid][k]) for cid in both) if both else None
    for k in ("oracle_attempts", "oracle_accepted", "wall_s"):
        result[k] = sum(a[cid][k] for cid in sorted(a))
        result["reference_"+k] = sum(b[cid][k] for cid in sorted(b))
        result["delta_"+k] = result[k] - result["reference_"+k]
    return result


def compare(rows):
    """Separate panel totals (empty target_id) and each blind target."""
    panels = _index(rows)
    table = []
    for panel in PANELS:
        if panel not in panels:
            continue
        for tid in (("", *BLIND) if panel == "blind" else ("",)):
            cells = [c for (_, t), c in sorted(panels[panel].items()) if not tid or t == tid]
            table.extend(_contrast(panel, tid, cells, a, b) for a, b in CONTRASTS)
    return table


def _matrix(panels):
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    # Rows are L2 fields. Each target has one block of three adjacent arms.
    blocks = []
    for panel in PANELS:
        if panel not in panels:
            continue
        cells = panels[panel]
        fields = sorted({sid for sid, _ in cells})
        goals = sorted({tid for _, tid in cells}, key=lambda t: next(
            (v["base"]["goal_km"], v["base"]["goal_mps"], t)
            for (_, k), v in cells.items() if k == t))
        if panel == "blind":
            goals = BLIND
        for start in range(0, len(goals), 4):
            blocks.append((panel, fields, goals[start:start+4]))
    height = sum(1.03+.31*len(fs) for _, fs, _ in blocks) + .59
    fig = Figure(figsize=(11.9, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 11.9)
    ax.set_ylim(height, 0)
    ax.set_axis_off()

    def label(x, y, txt, size=9.5, color=INK, bold=False, ha="center"):
        ax.text(x, y, txt, ha=ha, va="center", color=color, fontsize=size,
                fontweight="bold" if bold else "normal")

    def tile(x, y, category, width):
        _, face, ink, glyph = STYLES[category]
        ax.add_patch(Rectangle((x-width/2, y-.143), width, .286, fc=face, ec="none"))
        ax.scatter(x, y, marker=glyph, s=35, linewidth=1.15, edgecolors=ink,
                   facecolors="none" if category == COMPLETE[1] else ink)

    y = .20
    for panel, fields, goals in blocks:
        cells = panels[panel]
        label(.17, y, PANELS[panel], 11.2, bold=True, ha="left")
        label(.17, y+.31, "L2 扰动场", 9.3, color=MUTED, ha="left")
        for i, sid in enumerate(fields):
            label(.17, y+.63+.31*i, sid.removeprefix("L2_"), 9.4, ha="left")
        pitch = 10.14 / len(goals)
        for i, tid in enumerate(goals):
            x0 = 1.54 + pitch*i
            goal = next(cells[sid, tid]["base"] for sid in fields if (sid, tid) in cells)
            title = f'{goal["goal_km"]:.1f} km   /   {goal["goal_mps"]:.1f} m/s'
            label(x0+pitch/2, y, title, 9.5, bold=True)
            ax.plot([x0+.06, x0+pitch-.06], [y+.145]*2, lw=1, color="#A5BAC6")
            w = (pitch-.12)/3
            for j, (arm, name) in enumerate(ARMS.items()):
                x = x0+.06+(j+.5)*w
                label(x, y+.31, name, 8.6, color=MUTED)
                for f, sid in enumerate(fields):
                    if (sid, tid) in cells:
                        tile(x, y+.63+.31*f, cells[sid, tid][arm]["failure_category"], w-.025)
                    else:
                        label(x, y+.63+.31*f, "—", color=MUTED)
        y += 1.03 + .31*len(fields)
    used = {row["failure_category"] for cells in panels.values() for c in cells.values()
            for row in c.values()}
    legend = [k for k in STYLES if k in used]
    pitch = min(2.12, 11.55/len(legend))
    for i, cat in enumerate(legend):
        x = 5.95+(i-len(legend)/2+.13)*pitch
        tile(x, height-.32, cat, .30)
        label(x+.23, height-.32, STYLES[cat][0], 9.8, ha="left")
    return fig


def summarize(rows, out):
    """Write a no-clobber table and two outcome figures, returning the table."""
    table = compare(rows)
    import matplotlib as mpl
    from matplotlib import font_manager

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                             "PingFang SC", "SimHei") if f in fonts), None)
    require(font, "Chinese font required for the paired outcomes chart")
    out = Path(out)
    with mpl.rc_context({"font.family": font, "pdf.fonttype": 42}):
        fig = _matrix(_index(rows))
        for ext in ("png", "pdf"):
            image = BytesIO()
            metadata = {"CreationDate": None} if ext == "pdf" else {}
            fig.savefig(image, format=ext, dpi=300, metadata=metadata)
            put(out/("paired_outcomes."+ext), image.getvalue())
    csvfile(out/"comparison.csv", table, list(table[0]))
    return table
