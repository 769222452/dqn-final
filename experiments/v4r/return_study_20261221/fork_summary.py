"""Matched diagnostics for the six-arm, two-checkpoint development experiment.

Rows must already be bound to their parent state and receipt by the flight
auditor.  Unreached tasks keep the parent's failure and G in the full task
denominator, but have no measured branch advantage.  Never pool checkpoints.
"""
from collections import Counter, defaultdict
from io import BytesIO
import math
from pathlib import Path
import re
from statistics import fmean

from energy_compare import COMPLETE, REFUSAL, VIOLATION
from energy_plot import INK, MUTED, STYLES
from return_study.diagnose import csvfile
from return_study.records import put, require

TIMES = (600, 792)
GOALS = ("fork_goal_0", "fork_goal_1")
ARMS = {"base": "无干预", "up12": "增升 12 s", "up48": "增升 48 s",
        "down48": "减升 48 s", "coast48": "零档 48 s", "joint48": "联合 48 s"}
OUTCOMES = {
    COMPLETE[0]: ("hits", "END"), COMPLETE[1]: ("completed_misses", "END"),
    REFUSAL: ("certification_refusal", "NOT_CERTIFIED"),
    VIOLATION: ("violation", "TRUTH_VIOLATION"),
    "EXECUTION_REJECTED": ("execution_refusal", "EXECUTION_REFUSED"),
    "AERODYNAMIC_MODEL_DOMAIN_EXIT": ("domain_exit", "OUT_OF_DOMAIN"),
}
EPS = 1e-12


def _validate(r):
    require(isinstance(r, dict) and r.get("panel") == "fork" and r.get("arm") in ARMS,
            "unexpected arm or panel")
    require(type(r.get("t")) is int and r["t"] in TIMES and r.get("target_id") in GOALS,
            "wrong checkpoint or target")
    for key in ("case_id", "scenario_id"):
        value = r.get(key)
        require(isinstance(value, str) and value and value.strip() == value, "invalid " + key)
    require(isinstance(r.get("receipt"), str) and re.fullmatch("[0-9a-f]{64}", r["receipt"]),
            "invalid receipt")
    require(type(r.get("reached")) is bool and "interrupted" in r and
            (type(r["interrupted"]) is bool if r["reached"] else r["interrupted"] is None),
            "missing or impossible forecast label")
    for key in ("goal_km", "goal_mps", "range_km", "V_end", "dD_km", "dV_mps",
                "G", "t_end", "min_margin", "wall_s"):
        require(type(r.get(key)) in (float, int) and math.isfinite(r[key]), "invalid " + key)
    for key in ("oracle_attempts", "oracle_accepted", "n_committed", "n_switches"):
        require(type(r.get(key)) is int and r[key] >= 0, "invalid " + key)
    require(0 <= r["t_end"] <= 1200 and r["t_end"] % 3 == 0 and
            r["wall_s"] >= 0 and r["oracle_attempts"] >= r["oracle_accepted"], "invalid flight")
    require(r["t_end"] >= r["t"] if r["reached"] else r["t_end"] <= r["t"], "timing mismatch")
    require(3*r["n_committed"] == r["t_end"], "step count/clock mismatch")
    if "anchor" in r:
        z = r["anchor"]
        require((isinstance(z, str) and re.fullmatch("[0-9a-f]{64}", z)) if r["reached"]
                else z is None, "bad checkpoint identity")
    for x, goal, delta in (("range_km", "goal_km", "dD_km"), ("V_end", "goal_mps", "dV_mps")):
        require(r[goal] > 0 and math.isclose(r[x]-r[goal], r[delta], abs_tol=1e-9, rel_tol=0),
                "goal/terminal error mismatch")
    cat = r.get("failure_category")
    require(cat in OUTCOMES and isinstance(r.get("reason"), str)
            and r["reason"].split(":")[0] == OUTCOMES[cat][1] and
            r["reason"] not in ("OUT_OF_DOMAIN:ValueError", "OUT_OF_DOMAIN:FloatingPointError"),
            "unexpected failure")
    require(r.get("hit") is (cat == COMPLETE[0]) and (cat == VIOLATION) == (r["min_margin"] < -1e-7),
            "contradictory outcome")
    G = -4.
    if cat in COMPLETE:
        d, v = r["dD_km"], r["dV_mps"]
        require(r["reached"] and r["t_end"] == 1200 and r["hit"] == (abs(d)<=5 and abs(v)<=25),
                "invalid terminal tolerance or clock")
        G = 1. if r["hit"] else -min(.5*math.log2(math.hypot(d/5, v/25)), 3.)
    require(math.isclose(G, r["G"], abs_tol=EPS, rel_tol=0), "incorrect G")


def _index(rows):
    receipts, targets, cases, identities = set(), {}, {}, {}
    cells = defaultdict(dict)
    for r in rows:
        _validate(r)
        t, sid, tid, cid, arm, sig = (r[k] for k in ("t", "scenario_id", "target_id", "case_id", "arm", "receipt"))
        require(sig not in receipts, "duplicate receipt")
        receipts.add(sig)
        goal = r["goal_km"], r["goal_mps"]
        require(targets.setdefault(tid, goal) == goal, "target coordinates changed")
        require(cases.setdefault((sid, tid), cid) == cid and identities.setdefault(cid, (sid, tid)) == (sid, tid),
                "case mismatch")
        cell = cells[t, sid, tid]
        require(arm not in cell, "duplicate branch")
        if cell:
            other = next(iter(cell.values()))
            require(all(r.get(k) == other.get(k) for k in
                        ("reached", "interrupted", "anchor", "reference_reason", "reference_t_end")),
                    "checkpoint labels differ")
            if not r["reached"]:
                require(all(r[k] == other[k] for k in ("failure_category", "reason", "G", "t_end", "range_km",
                                                       "V_end", "min_margin")), "different parent outcomes")
        cell[arm] = r
    fields = sorted({s for s, _ in cases})
    require(len(fields) == 4 and len(set(targets.values())) == 2 and
            set(cells) == {(t, f, g) for t in TIMES for f in fields for g in GOALS} and
            all(set(c) == set(ARMS) for c in cells.values()), "expected 8 cases x 2 checkpoints x 6 arms")
    for s, g in cases:
        require(cells[600, s, g]["base"]["reached"] or not cells[792, s, g]["base"]["reached"],
                "later parent checkpoint without earlier checkpoint")
    return cells, fields, targets


def _pair(base, row):
    reached = base["reached"]
    delta = row["G"]-base["G"] if reached else None
    both = row["failure_category"] in COMPLETE and base["failure_category"] in COMPLETE
    r = {k: row[k] for k in ("case_id", "scenario_id", "target_id", "goal_km", "goal_mps", "t",
                             "reached", "interrupted", "arm", "receipt", "failure_category", "hit", "G")}
    r.update(anchor=row.get("anchor"), reference_receipt=base["receipt"], reference_category=base["failure_category"],
             reference_hit=base["hit"], reference_G=base["G"], delta_G=delta,
             sign=None if not reached else 1 if delta>EPS else -1 if delta < -EPS else 0,
             gain=row["hit"] and not base["hit"], loss=base["hit"] and not row["hit"],
             paired_completed=both)
    for k in ("dD_km", "dV_mps"):
        r["paired_abs_"+k] = abs(row[k]) if both else None
        r["reference_paired_abs_"+k] = abs(base[k]) if both else None
        r["paired_delta_abs_"+k] = abs(row[k])-abs(base[k]) if both else None
    return r


def _mean(values):
    v = [z for z in values if z is not None]
    return fmean(v) if v else None


def _summary(t, subset, arm, pts):
    n = len(pts)
    measured = sum(r["reached"] for r in pts)
    s = dict(t=t, subset=subset, arm=arm, n=n, reached=measured, unreached=n-measured,
             scenarios=len({r["scenario_id"] for r in pts}),
             interrupted=sum(r["interrupted"] is True for r in pts))
    for prefix, key in (("", "failure_category"), ("reference_", "reference_category")):
        counts = Counter(r[key] for r in pts)
        for cat, (name, _) in OUTCOMES.items():
            s[prefix+name] = counts[cat]
        s[prefix+"hit_rate"] = counts[COMPLETE[0]] / n if n else None
    gains, losses = (sum(r[k] for r in pts) for k in ("gain", "loss"))
    s.update(gains=gains, losses=losses, net_hits=gains-losses,
             delta_hit_rate=(gains-losses)/n if n else None,
             positive=sum(r["sign"]==1 for r in pts), negative=sum(r["sign"]==-1 for r in pts),
             zero=sum(r["sign"]==0 for r in pts), mean_G=_mean(r["G"] for r in pts),
             reference_mean_G=_mean(r["reference_G"] for r in pts),
             mean_delta_G=_mean(r["G"]-r["reference_G"] for r in pts),
             mean_measured_delta_G=_mean(r["delta_G"] for r in pts),
             paired_completed=sum(r["paired_completed"] for r in pts))
    for k in ("dD_km", "dV_mps"):
        for tag in ("paired_abs_", "reference_paired_abs_", "paired_delta_abs_"):
            s[tag+k] = _mean(r[tag+k] for r in pts)
    return s


def _tables(cells, fields):
    table, pairs = [], []
    for t in TIMES:
        for arm in ARMS:
            group = [_pair(c["base"], c[arm]) for c in (cells[t, sid, tid] for tid in GOALS for sid in fields)]
            pairs.extend(group)
            table.append(_summary(t, "all", arm, group))
            table.append(_summary(t, "interrupted", arm, [r for r in group if r["interrupted"] is True]))
    return table, pairs


def compare(rows):
    cells, fields, _ = _index(rows)
    return _tables(cells, fields)[0]


def _matrix(cells, fields, targets):
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    fig = Figure(figsize=(13.25, 5.90))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.25)
    ax.set_ylim(5.90, 0)
    ax.set_axis_off()

    def label(x, y, s, size=9., color=INK, bold=False, ha="center"):
        ax.text(x, y, s, fontsize=size, ha=ha, va="center", color=color,
                fontweight="bold" if bold else "normal")

    def tile(x, y, w, cat):
        _, face, ink, marker = STYLES[cat]
        ax.add_patch(Rectangle((x-w/2, y-.16), w, .32, fc=face, ec="none"))
        ax.scatter(x, y, marker=marker, s=36, linewidth=1.1, edgecolors=ink,
                   facecolors="none" if cat == COMPLETE[1] else ink)

    stride, step, pitch = 6.07, .362, .835
    for k, t in enumerate(TIMES):
        x0 = 1.08+stride*k
        label(x0+2.99, .21, f"{t} s 起的干预请求", 11.5, bold=True)
        ax.plot([x0, x0+5.96], [.415, .415], lw=1, color="#A5BAC6")
        label(x0+.44, .60, "长预测", color=MUTED)
        for j, title in enumerate(ARMS.values()):
            label(x0+.92+pitch*(j+.5), .60, title, 8.65, color=MUTED)
    label(.14, .60, "L2 扰动场", color=MUTED, ha="left")
    for b, tid in enumerate(GOALS):
        y = .985+2.16*b
        d, v = targets[tid]
        ax.add_patch(Rectangle((.11, y-.155), 12.97, .31, fc="#EFF3F7", ec="none"))
        label(.19, y, f"目标 {b+1}     {d:.3f} km   /   {v:.3f} m/s", 10., bold=True, ha="left")
        for i, sid in enumerate(fields):
            yy = y+.40+i*step
            label(.15, yy, sid.removeprefix("L2_"), 9.4, ha="left")
            for k, t in enumerate(TIMES):
                x0 = 1.08+stride*k
                cell = cells[t, sid, tid]
                flag = cell["base"]["interrupted"]
                label(x0+.44, yy, {True:"全中断",False:"有完整",None:"未抵达"}[flag],
                      color="#995F31" if flag else MUTED)
                for j, arm in enumerate(ARMS):
                    r = cell[arm]
                    x = x0+.92+pitch*(j+.5)
                    if r["reached"]:
                        tile(x, yy, pitch-.026, r["failure_category"])
                    else:
                        label(x, yy, "—", color=MUTED)
    used = {r["failure_category"] for c in cells.values() for r in c.values() if r["reached"]}
    keys = [k for k in STYLES if k in used]
    if any(not c["base"]["reached"] for c in cells.values()):
        keys.append(None)
    dx = min(2., 12.85/len(keys))
    for i, cat in enumerate(keys):
        x = 6.62+dx*(i-len(keys)/2+.12)
        if cat is None:
            label(x, 5.4, "—", color=MUTED)
            label(x+.21, 5.4, "未抵达", ha="left")
        else:
            tile(x, 5.4, .30, cat)
            label(x+.21, 5.4, STYLES[cat][0], ha="left")
    return fig


def summarize(rows, out):
    """Save 96 pair records, 24 summary rows and a vector/raster matrix. No overwrites."""
    import matplotlib as mpl
    from matplotlib import font_manager

    cells, fields, goals = _index(rows)
    table, pairs = _tables(cells, fields)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                             "PingFang SC", "SimHei") if f in fonts), None)
    require(font, "Chinese font required for paired matrix")
    out = Path(out)
    with mpl.rc_context({"font.family": font, "pdf.fonttype": 42}):
        fig = _matrix(cells, fields, goals)
        for ext in ("pdf", "png"):
            buf = BytesIO()
            fig.savefig(buf, format=ext, dpi=300,
                        metadata={"CreationDate": None} if ext == "pdf" else {})
            put(out/("fork_outcomes."+ext), buf.getvalue())
    csvfile(out/"fork_comparison.csv", table, list(table[0]))
    csvfile(out/"fork_pairs.csv", pairs, list(pairs[0]))
    return table
