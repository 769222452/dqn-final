"""Balanced, paired summaries for the sealed panel. No simulation or model selection."""
from collections import Counter
import csv
from hashlib import sha256
from html import escape
import io
import json
from math import fsum, isfinite, log, sqrt
import os
from pathlib import Path
import tempfile

from . import space

METHODS = dict(teacher="强教师", v15="历史 v15", prior_ars="历史 ARS",
               bc="初始 BC", dagger="本轮 DAgger", ars="本轮 ARS")
STATUS = dict(MASTERED=("Mastered", "#00665f"), LEARNABLE=("Learnable", "#89c9bc"),
              PROVISIONAL=("Provisional", "#ffd281"), UNKNOWN=("Unknown", "#e5e9ee"),
              PROVEN_INFEASIBLE=("Proven infeasible", "#755287"))


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _json(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf8")


def _csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf8")


def _publish(path, data):
    """Resume by comparing bytes. Never replace a completed artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".publish-", delete=False)
        pending = Path(tmp.name)
        try:
            with tmp as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            try:
                if os.name == "nt":
                    os.rename(pending, path)
                else:
                    os.link(pending, path)
            except FileExistsError:
                pass
        finally:
            pending.unlink(missing_ok=True)
    _check(not path.is_symlink() and path.read_bytes() == data, f"report changed: {path}")
    return sha256(data).hexdigest()


def _bound(mu, n, low, high):
    # Independent within fixed strata. This bound does not require identical hit rates.
    if not n:
        return None, None
    radius = (high - low) * sqrt(log(40) / (2 * n))
    return max(low, mu - radius), min(high, mu + radius)


def _mean(values):
    return fsum(values) / len(values) if values else None


def _metrics(rows, cell=False):
    n = len(rows)
    hits = sum(r["hit"] for r in rows)
    p = hits / n if n else None
    lo, hi = space.wilson(hits, n) if cell else _bound(p, n, 0, 1)
    complete = [r for r in rows if not r["failed"]]
    return dict(n=n, hits=hits, hit_rate=p, low95=lo, high95=hi,
                mean_G=_mean([r["G"] for r in rows]),
                failed=n-len(complete), early_end=sum(r["t_end"] < 1200 for r in rows),
                physical=sum(r["physical_violation"] for r in rows),
                certification_rejected=sum(r["failure_category"] == "CERTIFICATION_REJECTED" for r in rows),
                execution_rejected=sum(r["failure_category"] == "EXECUTION_REJECTED" for r in rows),
                domain_exit=sum(r["failure_category"] == "AERODYNAMIC_MODEL_DOMAIN_EXIT" for r in rows),
                nominal_audit_rejections=sum(r["evidence_stats"]["nominal_audit_rejections"] for r in rows),
                completed=len(complete),
                mae_range_km=_mean([abs(r["dD_km"]) for r in complete]),
                mae_speed_mps=_mean([abs(r["dV_mps"]) for r in complete]))


def _paired(left, right):
    """Each pair shares both target and L2 field. Left minus right."""
    pairs = list(zip(left, right, strict=True))
    n = len(pairs)
    gained = sum(x["hit"] and not y["hit"] for x, y in pairs)
    lost = sum(y["hit"] and not x["hit"] for x, y in pairs)
    delta = (gained - lost) / n if n else None
    lo, hi = _bound(delta, n, -1, 1)
    reward = _mean([x["G"] - y["G"] for x, y in pairs])
    rlo, rhi = _bound(reward, n, -5, 5)
    return dict(n=n, gained=gained, lost=lost, hit_rate_delta=delta, hit_low95=lo, hit_high95=hi,
                mean_G_delta=reward, G_low95=rlo, G_high95=rhi,
                new_failed=sum(x["failed"] and not y["failed"] for x, y in pairs),
                new_physical=sum(x["physical_violation"] and not y["physical_violation"] for x, y in pairs))


def _panel(cells, final, panel, frozen):
    """Bind records to the actual frozen controllers before computing any statistics."""
    from .evidence import validate_final
    aliases = validate_final(final, panel, frozen)
    indices = {k: [] for k in cells}
    for p in panel:
        indices[p["cell"]].append(p["case"]["scenario"]["seed"])
    _check(len(indices) == space.SHAPE[0] * space.SHAPE[1] and
           all(len(a) == space.PER_CELL for a in indices.values()), "unbalanced independent grid")
    by_method = {m: {} for m in METHODS if m == "teacher" or m in frozen["models"]}
    for item in final:
        by_method[item["method"]][item["case"]["scenario"]["seed"]] = item["row"]
    return indices, by_method, aliases


def check_history(root, experiment, history, frozen):
    """A decision is immutable after admission. Refresh is a separate observation."""
    from .contract import c, digest, HIST, SPEC
    root = Path(root)
    gates = history if space.CENTER_ONLY else history[:-1]
    limit = SPEC["round_limit"]
    _check(2 <= len(gates) <= limit + 1 and gates[0]["stage"] == "BC" and
           [h["generation"] for h in gates] == list(range(len(gates))), "invalid stage order")
    first, last = history[0], history[-1]
    if space.CENTER_ONLY:
        _check(len(gates) == limit + 1 and last["stop_reason"] == "ROUND_LIMIT" and
               all(h["stop_reason"] is None for h in gates[:-1]), "invalid center stopping rule")
    else:
        _check(last["stage"] == "ARS" and last["generation"] == limit + 1, "invalid stage order")
    anchor = c.read(root/"dagger_frozen.json")
    _check(frozen["key"] == anchor["key"] == experiment and
           c.read(root/"history.json") == history and digest(history) == frozen["decisions"] and
           anchor["gate_history"] == digest(gates) and anchor["reason"] == last["stop_reason"] and
           anchor["model"] == gates[-1]["model"] == frozen["models"]["dagger"] and
           frozen["teacher_sha"] == c.teacher_model()["sha256"], "inconsistent frozen history")
    models = dict(HIST, bc=first["model"], dagger=anchor["model"])
    if not space.CENTER_ONLY and last["accepted"]:
        models["ars"] = last["model"]
    _check(frozen["models"] == models and frozen["applied"] == last["model"], "frozen role mismatch")
    previous = None
    for i, h in enumerate(history):
        g = h["generation"]
        stage = "BC" if i == 0 else "ARS" if i == len(gates) else "DAgger"
        _check(h["stage"] == stage and h["experiment"] == experiment and
               h["parent"] == previous and type(h["accepted"]) is bool and
               h["model"] == (h["candidate"] if h["accepted"] else previous) and
               h["model"] and c.read(root/"decisions"/f"g{g:02d}.json") == h,
               "decision chain mismatch")
        if stage == "ARS":
            _check(h["collector"] is None and h["observations"] is None and
                   all(h[k] == history[i-1][k] for k in ("map_generation", "map_policy", "grid",
                                                         "map_sha256", "mastered", "witnessed")),
                   "ARS has no new collection")
        else:
            obs = h["observations"]
            _check(h["collector"] == h["map_policy"] == obs["policy_hash"] == previous and
                   obs["selected"] == h["model"] and h["map_generation"] == obs["generation"] == g
                   and obs["stop"] == (i == len(gates)-1), "collector/selected mismatch")
            if space.CENTER_ONLY:
                budget = SPEC["budgets"]
                admit = h["admission"]
                counts = admit["protected_counts"]
                _check(len(counts) == budget["cells"] and
                       all(n * len(counts) == budget["admit"] for n in counts.values()) and
                       admit["group_counts"]["core"] == budget["admit"] and
                       not admit["insufficient_cells"] and admit["coverage_status"] == "FULL_QUOTA",
                       "unbalanced center admission")
                _check(obs["n"] == budget["fit"] and
                       h["flights"] == (1 if i == 0 else 2) * (budget["fit"] + budget["hold"] + budget["admit"]),
                       "center collection budget mismatch")
        previous = h["model"]


def _sets(cells):
    rules = dict(grid=lambda c: True, witnessed=lambda c: c["witnesses"] > 0,
                 reliable=lambda c: c["witnesses"] >= 2, mastered=lambda c: c["status"] == "MASTERED",
                 unknown=lambda c: c["status"] == "UNKNOWN", unvisited=lambda c: not c["teacher_n"],
                 no_witness=lambda c: not c["witnesses"])
    return {name: [k for k in sorted(cells) if rule(cells[k])] for name, rule in rules.items()}


def _tables(cells, indices, by_method, groups, aliases):
    metrics, paired, by_cell, cases, coverage = [], [], [], [], []
    deployed = list(by_method)[-1]
    for subset, keys in groups.items():
        seeds = [s for k in keys for s in indices[k]]
        values = {m: [a[s] for s in seeds] for m, a in by_method.items()}
        for m, rows in values.items():
            metrics.append(dict(subset=subset, method=m, alias_of=aliases.get(m), cells=len(keys),
                                cells_with_hit=sum(any(by_method[m][s]["hit"] for s in indices[k]) for k in keys),
                                **_metrics(rows)))
        comparisons = [(deployed, m) for m in values if m != deployed]
        if deployed != "dagger":
            comparisons.append(("dagger", "bc"))
        compared = set()
        for a, b in comparisons:
            pair = (aliases.get(a, a), aliases.get(b, b))
            if pair[0] == pair[1] or pair in compared:
                continue
            compared.add(pair)
            paired.append(dict(subset=subset, method=a, reference=b, **_paired(values[a], values[b])))
    for k in sorted(cells):
        c = cells[k]
        s0, s1, v0, v1 = c["bounds"]
        lo, hi = space.wilson(c["student_hits"], c["student_n"])
        coverage.append(dict(cell=k, range_min_km=s0, range_max_km=s1, speed_min_mps=v0,
                             speed_max_mps=v1, fit_witnesses=c["witnesses"], prior_targets=len(c["prior"]),
                             status=c["status"], fit_teacher_hits=c["teacher_hits"], fit_teacher_n=c["teacher_n"],
                             observation=c["observation"], mastery_event=c["mastery_event"],
                             refresh_hits=c["student_hits"], refresh_n=c["student_n"],
                             refresh_low95=lo, refresh_high95=hi))
        for m, records in by_method.items():
            rows = [records[s] for s in indices[k]]
            by_cell.append(dict(cell=k, method=m, **_metrics(rows, cell=True)))
            for r in rows:
                cases.append(dict(cell=k, method=m, **{key: r[key] for key in (
                    "case_id", "seed", "target_range_km", "target_speed_mps", "hit", "G", "failed",
                    "physical_violation", "failure_category", "t_end", "dD_km", "dV_mps")},
                    nominal_audit_rejections=r["evidence_stats"]["nominal_audit_rejections"]))
    return metrics, paired, by_cell, cases, coverage


def _progress(history, cells):
    result = []
    seen = set()
    for h in history:
        fired, current, n = set(h["witnessed"]), set(h["mastered"]), h["flights"]
        _check(seen <= fired <= set(cells) and current <= set(cells) and n >= 0
               and isfinite(h["seconds"]) and h["seconds"] >= 0, "invalid generation coverage or cost")
        new = len(fired - seen)
        obs = h["observations"]
        admission = h["admission"]
        row = dict(generation=h["generation"], stage=h["stage"], collector=h["collector"],
                   parent=h["parent"], map_policy=h["map_policy"], map_generation=h["map_generation"],
                   accepted=h["accepted"], model=h["model"],
                   candidate=h["candidate"], flights=n, seconds=h["seconds"], witnessed=len(fired),
                   witnessed_fraction=len(fired)/len(cells), new_witnessed=new if obs else None,
                   new_per_1000_flights=1000*new/n if n and obs else None,
                   mastered=len(current) if obs else None, mastered_fraction=len(current)/len(cells) if obs else None,
                   quota_status=admission["coverage_status"], protected_n=len(admission["protected_counts"]),
                   low_n_cells=" ".join(admission["insufficient_cells"]),
                   stagnant=obs["stagnant"] if obs else None,
                   reasons=" | ".join(h["reasons"]))
        for key in ("first_mastered", "reacquired_mastered", "lost_mastered",
                    "never_observed", "not_retested", "insufficient"):
            row[key] = len(obs[key]) if obs else None
        for arm in ("candidate", "parent"):
            a = h[arm + "_metrics"] or {}
            row.update({arm + "_" + x: a.get(x) for x in ("n", "hits", "mean_G", "failed", "physical")})
        result.append(row)
        seen = fired
    return result


def _map(state, generation=None, fixed=None, method=None):
    """Two aligned grids with explicit counts. Empty evidence is a separate visual state."""
    s0, _, v0, _ = space.BOUNDS
    ds, dv = space.STEP
    nx, ny = space.SHAPE
    # Keep room for both legends and axis titles even for the 2 × 2 center grid.
    dx, dy = max(45, 540 // nx), max(37, 300 // ny)
    w, h, top = dx * nx, dy * ny, 109
    origins = (73, 73 + w + 95)
    width, height = origins[-1] + w + 42, top + h + 135
    source = state["policy_hash"]
    actor = ("student " + source[:12]) if source else "teacher only"
    title = ("Independent evaluation" if fixed is not None else f"Fit collection {generation:02d}") + "  /  " + actor
    caption = "ARS" if method == "ars" else "DAgger"
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" role="img"><title>{title}</title>',
             '<style>text {font-family:Arial,Helvetica,sans-serif;font-variant-numeric:tabular-nums}</style>',
             '<rect width="100%" height="100%" fill="#ffffff"/>']

    def text(x, y, value, size=12, color="#1b3345", anchor="middle", bold=False, rotate=False):
        attr = f'transform="rotate(-90 {x} {y})"' if rotate else ""
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
                     f'font-weight="{700 if bold else 400}" {attr}>{escape(str(value))}</text>')

    def box(x, y, color, a=13, b=13):
        parts.append(f'<rect x="{x}" y="{y}" width="{a}" height="{b}" fill="{color}"/>')

    text(22, 29, title, 21, anchor="start", bold=True)
    text(width-30, 29, "L2   /   1,200 s   /   seed 17", 14, anchor="end")
    for p, x in enumerate(origins):
        label = "A    Curriculum status" if p == 0 else (
            f"B    Fixed panel  /  {caption}" if fixed is not None else "B    Student observations")
        note = ("Distinct fit targets hit by either controller" if p == 0 else
                ("Hits / new targets in each cell" if fixed is not None else "Cumulative fit hits / trials for this collector"))
        text(x, 61, label, 16, anchor="start", bold=True)
        text(x, 82, note, 13, "#536776", "start")
        for i in range(nx + 1):
            text(x+dx*i, top+h+16, f"{s0+ds*i:g}", 11)
        for j in range(ny + 1):
            text(x-7, top+h-dy*j+4, f"{v0+dv*j:g}", 11, anchor="end")
        text(x+w/2, top+h+39, "Target range (km)", 13)
        text(x-49, top+h/2, "Target terminal speed (m/s)", 13, rotate=True)
    colors = ["#f6ede0", "#c6e1d8", "#82bfb4", "#267b79", "#064f57"]
    for k, c in sorted(state["cells"].items()):
        i, j = c["index"]
        y = top + (ny-1-j)*dy
        x = origins[0] + i*dx
        status = c["status"]
        box(x, y, STATUS[status][1], dx-1, dy-1)
        color = "#ffffff" if status in ("MASTERED", "PROVEN_INFEASIBLE") else "#193447"
        text(x+dx/2, y+dy/2+4, c["witnesses"] if c["teacher_n"] else "–",
             22 if space.CENTER_ONLY else 13, color)
        hits, n = fixed[k] if fixed is not None else (c["student_hits"], c["student_n"])
        _check(0 <= hits <= n, "bad student counts")
        level = round(4*hits/n) if n else -1
        x = origins[1] + i*dx
        box(x, y, colors[level] if n else "#e5e9ee", dx-1, dy-1)
        text(x+dx/2, y+dy/2+4, f"{hits}/{n}" if n else "–", 22 if space.CENTER_ONLY else 11,
             "#ffffff" if level >= 3 else "#193447")
    x = origins[0]
    y = top+h+64
    for label, color in STATUS.values():
        box(x, y, color)
        text(x+17, y+11, label, 11, anchor="start")
        x += 25 + len(label)*5.9
    x = origins[1]
    for i, color in enumerate(colors):
        box(x+i*70, y, color)
        text(x+i*70+17, y+11, f"{25*i}%", 11, anchor="start")
    box(x+350, y, "#e5e9ee")
    text(x+367, y+11, "No trials", 11, anchor="start")
    text(origins[0], height-22,
         "Dashes mark missing observations. Counts describe sampled targets only. No interpolation or reachability guarantee.",
         13, "#536776", "start")
    return ("".join(parts) + "</svg>\n").encode("utf8")


def _map_name(generation):
    return f"maps/g{generation:02d}.svg"


def snapshot(root, generation, state):
    return _publish(Path(root)/"report"/_map_name(generation), _map(state, generation))


def _pct(value):
    return "—" if value is None else f"{value:.2%}"


def _num(value):
    return "—" if value is None else f"{value:.3f}"


def _ci(row):
    if not row["n"]:
        return "—"
    return f'{_pct(row["hit_rate"])} [{_pct(row["low95"])}, {_pct(row["high95"])}]'


def _score(metrics):
    if not metrics or not metrics["n"]:
        return "—"
    return f'{metrics["hits"]}/{metrics["n"]}，{metrics["mean_G"]:.3f}'


def _text(value):
    return str(value).replace("|", "／").replace("\n", " ")


def _paper(metrics, paired, deployed):
    names = dict(teacher="Teacher", v15="Historical DAgger v15", prior_ars="Historical ARS",
                 bc="Initial BC", dagger="Adaptive DAgger", ars="Adaptive DAgger + ARS")
    if space.CENTER_ONLY:
        names["dagger"] = "Center DAgger"
    per_cell = "four" if space.PER_CELL == 4 else str(space.PER_CELL)
    lines = ["# Goal-conditioned morphing control", "",
             "**Table 1. Joint success and terminal errors on the independent grid.**", "",
             "| Controller | Hits / trials | Success [95% CI] | Mean return | Cells hit / total | Completed | Range MAE (km) | Speed MAE (m/s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a in metrics:
        if a["subset"] == "grid":
            lines.append(f'|{names[a["method"]]}|{a["hits"]}/{a["n"]}|{_ci(a)}|{_num(a["mean_G"])}|'
                         f'{a["cells_with_hit"]}/{a["cells"]}|{a["completed"]}|'
                         f'{_num(a["mae_range_km"])}|{_num(a["mae_speed_mps"])}|')
    for a in metrics:
        if a["subset"] == "grid" and a["alias_of"]:
            lines += ["", f'{names[a["method"]]} and {names[a["alias_of"]]} use the same frozen weights. '
                      "Both sets of flights are retained. They do not constitute independent policies."]
    if space.CENTER_ONLY:
        d0, d1, v0, v1 = space.BOUNDS
        lines += ["", f"All estimates apply to the {space.SHAPE[0]} × {space.SHAPE[1]} center grid "
                  f"({d0:g}–{d1:g} km, {v0:g}–{v1:g} m/s)."]
    lines += ["", f"Each cell contributes {per_cell} new targets with independent L2 disturbances. A hit requires "
              "safe completion at 1,200 s and simultaneous absolute errors within 5 km and 25 m/s. "
              "Success and mean return include all trials. Errors use completed trials only. "
              "A cell counts as hit after one or more successful trials.", "",
              "**Table 2. Paired changes on the same targets and disturbance fields.**", "",
              "| Controller | Reference | Gained | Lost | Success change (pp) [95% CI] | Return change [95% CI] |",
              "|---|---|---:|---:|---:|---:|"]
    for a in paired:
        if a["subset"] == "grid":
            lines.append(f'|{names[a["method"]]}|{names[a["reference"]]}|{a["gained"]}|{a["lost"]}|'
                         f'{a["hit_rate_delta"]*100:+.2f} [{a["hit_low95"]*100:+.2f}, {a["hit_high95"]*100:+.2f}]|'
                         f'{a["mean_G_delta"]:+.3f} [{a["G_low95"]:+.3f}, {a["G_high95"]:+.3f}]|')
    lines += ["", f'The final policy was {names[deployed]}. All changes subtract the reference from the controller. '
              "Intervals use two-sided Hoeffding bounds for independent tasks within fixed strata. "
              "Each interval concerns one comparison and conditions on one training run (seed 17).", "",
              "**Table 3. Execution outcomes on the independent grid.**", "",
              "| Controller | Unfinished | Early termination | Physical violation | Certification rejection | Execution rejection | Domain exit | Nominal audit rejections |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a in metrics:
        if a["subset"] == "grid":
            lines.append(f'|{names[a["method"]]}|{a["failed"]}|{a["early_end"]}|{a["physical"]}|'
                         f'{a["certification_rejected"]}|{a["execution_rejected"]}|{a["domain_exit"]}|'
                         f'{a["nominal_audit_rejections"]}|')
    lines += ["", "Columns may overlap. Nominal audit rejections count events. Other columns count flights.", ""]
    return "\n".join(lines).encode("utf8")


def _report(experiment, history, state, total, groups, progress, metrics, paired, deployed, cases):
    from .contract import SPEC
    last = history[-1]
    training = sum(p["flights"] for p in progress)
    refresh = sum(c["student_n"] for c in state["cells"].values())
    count = len(groups["grid"])
    witnessed = len(groups["witnessed"])
    mastered = len(groups["mastered"])
    n_prior = sum(bool(c["prior"]) for c in state["cells"].values())
    coverage = sum(c["global_n"] > 0 for c in state["cells"].values())
    draws = Counter(r["source"] for c in state["cells"].values() for r in c["evidence"])
    paired_fit = [r for c in state["cells"].values() for r in c["evidence"] if r["student"]]
    only_teacher = sum(r["teacher"]["hit"] and not r["student"]["hit"] for r in paired_fit)
    only_student = sum(r["student"]["hit"] and not r["teacher"]["hit"] for r in paired_fit)
    grid = {a["method"]: a for a in metrics if a["subset"] == "grid"}
    slices = {a["subset"]: a for a in metrics if a["method"] == deployed}
    main = grid[deployed]
    d0, d1, v0, v1 = space.BOUNDS
    ds, dv = space.STEP
    if space.CENTER_ONLY:
        budget = SPEC["budgets"]
        title = "# 中心区域单种子 DAgger 实验"
        schedule = (f'初始 BC 后固定训练 {len(history)-1} 轮 DAgger，不因覆盖率停滞而提前结束。'
                    f'每代在这 {count} 格内均衡抽取 {budget["fit"]} 个拟合任务、'
                    f'{budget["hold"]} 个内验任务和 {budget["admit"]} 个采纳任务。')
        sampling = (f'中心区域共抽取 {draws["center"]} 个拟合任务，每格 {draws["center"]//count} 个。'
                    '各格只统计本次训练新获得的成功见证。')
        prior_note = ""
        n_admit = budget["admit"] // count
        strata = (f'全部 {count} 格均受保护，每代每格有 {n_admit} 个采纳任务。'
                  f'每格少命中 1 例就会下降 {100/n_admit:.2f} 个百分点，超过 2 个百分点的上限。'
                  '因此每格命中数都须守住父模型的水平。')
        collection = "初始 BC 尚无学生采集记录。"
        panel_note = f"独立面板每格抽取 {space.PER_CELL} 个目标及其独立扰动。"
        scope = ("## 结果适用范围\n\n"
                 "本次成功率只描述上述中心区域内均匀抽取目标与 L2 扰动的表现。"
                 "历史成功率未计入本次结果。历史模型均在本次独立面板上重新评价。")
    else:
        title = "# 自适应任务空间探索与单种子 DAgger 实验"
        schedule = "末轮以完整任务回报优化修正网络六个输出偏置。"
        sampling = (f'拟合阶段保留区 {draws["retain"]} 例、待学区 {draws["learn"]} 例、相邻方向探索 {draws["frontier"]} 例、'
                    f'全局探索 {draws["global"]} 例。全局抽样访问了 {coverage}/{count} 格。')
        prior_note = f'历史成功点落在 {n_prior} 格，其中有 {len(state["overlaps"])} 对目标的容差框重叠。'
        strata = ("非保护区整体、其中的本轮新发现格和既有见证格分别要求命中数与平均回报不降。"
                  "保护区整体和每个保护格允许至多 2 个百分点的降幅。"
                  "样本至少 10 例且父模型达 80% 的保护分组须守住 80%。"
                  "不足 10 例仍核对降幅，不能据此确认守住 80%。")
        collection = "初始 BC 尚无学生采集记录，ARS 不改变探索记录。"
        panel_note = "独立面板每格只抽取四个目标及其扰动。"
        scope = Path(__file__).with_name("history_zh.md").read_text(encoding="utf8").replace("# 历史", "## 历史", 1).strip()
    lines = [
        title, "",
        f'最终采用 **{METHODS[deployed]}**。在 {count} 格的独立评价中命中 '
        f'**{main["hits"]}/{main["n"]}（{_pct(main["hit_rate"])}）**，平均回报为 {_num(main["mean_G"])}。'
        f'独立面板上至少命中一次的格子有 {main["cells_with_hit"]} 个。'
        f'冻结后复核得到 {mastered} 个掌握格，' + (
            f'这些格子的独立评价命中 {slices["mastered"]["hits"]}/{slices["mastered"]["n"]}。'
            if mastered else "没有可报告的掌握格独立命中率。"), "",
        f'实验标识 `{experiment}`。最终学生 `{last["model"]}`。训练种子为 17。', "",
        "## 任务及数据划分", "",
        f'候选航程 {d0:g}–{d1:g} km，目标末速 {v0:g}–{v1:g} m/s。每格 {ds:g} km × {dv:g} m/s。'
        "本轮由随机初始化的统一学生进行行为克隆，后续 DAgger 从最近采纳的模型继续训练。"
        "历史 v15 和历史 ARS 权重只作对照。两张网络沿用初始 BC 的归一化参数并更新全部可训练权重。"
        "教师同场景命中后，只有通过有效性和可执行性检查的标签进入监督。"
        f"按新旧样本、任务格、扰动场及访问记录平衡训练权重。{schedule}", "",
        "任务为 1,200 s 无动力滑翔，L2 扰动，2,091 个构型，变构过渡 8 s。"
        "计划、请求、认证执行周期依次为 48、12、3 s。保留双阶段代理与后置校正，关闭真实 OCP 备用接管和 30 s 前视。"
        "所有策略均在零档请求时将初始构型参考阻力按 25% 权重纳入排序。"
        "命中要求正常完成、无实际越限，航程误差在 ±5 km 内，末速误差在 ±25 m/s 内。", "",
        f'每格预先独立抽取 {space.PER_CELL} 个新目标，各配一个新 L2 场。所有方法使用相同目标和场景。'
        "这批目标在冻结后统一评价，没有参与课程、拟合、复核掌握状态或选模。每格等权，分母包括所有中断及未命中。", "",
        "![课程状态和独立评价命中地图](independent.svg)", "",
        "## 全网格独立对照", "",
        "|策略|命中 / 总数|成功率及 95% 区间|平均 G|未完成|提前结束|物理越限|认证拒绝终止|正常完成数|航程 MAE (km)|末速 MAE (m/s)|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m, a in grid.items():
        lines.append(f'|{METHODS[m]}|{a["hits"]}/{a["n"]}|{_ci(a)}|{_num(a["mean_G"])}|{a["failed"]}|'
                     f'{a["early_end"]}|{a["physical"]}|{a["certification_rejected"]}|{a["completed"]}|'
                     f'{_num(a["mae_range_km"])}|{_num(a["mae_speed_mps"])}|')
    for m, a in grid.items():
        if a["alias_of"]:
            lines += ["", f'**{METHODS[m]} 与 {METHODS[a["alias_of"]]} 共用同一份冻结权重。** '
                      "两组飞行都保留，不把重复模型当成两种独立策略计算增益。"]
    lines += ["", "终点平均绝对误差（MAE）只用各自正常完成的任务。提前结束按实际时长不足 1,200 s 计。"
              "认证拒绝终止与名义审计拒绝次数分列，后者可在一条轨迹中多次发生。上述列可能重叠。", "",
              "### 同场景差值", "",
              "|策略相对对照|新增命中|丢失命中|命中差，百分点及 95% 区间|平均回报差及 95% 区间|新增未完成|新增越限|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for a in paired:
        if a["subset"] == "grid":
            lines.append(f'|{METHODS[a["method"]]} 相对 {METHODS[a["reference"]]}|{a["gained"]}|{a["lost"]}|'
                         f'{100*a["hit_rate_delta"]:+.2f} [{100*a["hit_low95"]:+.2f}, {100*a["hit_high95"]:+.2f}]|'
                         f'{a["mean_G_delta"]:+.3f} [{a["G_low95"]:+.3f}, {a["G_high95"]:+.3f}]|'
                         f'{a["new_failed"]}|{a["new_physical"]}|')
    categories = Counter(c["failure_category"] for c in cases if c["method"] == deployed and not c["hit"])
    lines += ["", "最终策略未命中分类为 " + ("，".join(f"{k} {v} 例" for k,v in sorted(categories.items())) or "无") + "。", "",
              "## 发现与掌握", "",
              sampling +
              f'在 {len(paired_fit)} 个师生同场景拟合任务中，仅教师命中 {only_teacher} 例，仅学生命中 {only_student} 例。'
              "不同代的学生可能不同，这些计数仅描述采样结果。", "",
              prior_note +
              f'以本轮拟合任务上教师或学生至少命中一个目标为发现，'
              f'覆盖 {witnessed}/{count} 格（{witnessed/count:.2%}）。每格只计一次，重叠容差框不叠加面积。'
              f'冻结后以 {refresh} 次新飞行复核。按同一学生至少 10 次、观测命中率至少 90%、'
              f'无失败或越限的规则，掌握覆盖 {mastered}/{count} 格（{mastered/count:.2%}）。'
              "掌握是有限样本判据，不能证明真实成功率已超过 90%。掌握复核与独立评价分别列出分母与区间。", "",
              "|最终策略评价范围|格数|占候选网格|独立命中 / 总数|成功率及 95% 区间|平均 G|",
              "|---|---:|---:|---:|---:|---:|"]
    names = dict(grid="全部新目标", witnessed="有本轮成功见证", reliable="至少两个成功见证",
                 mastered="已掌握", unknown="状态未知", unvisited="未在拟合阶段访问", no_witness="无本轮拟合成功见证")
    for key, name in names.items():
        a = slices[key]
        lines.append(f'|{name}|{a["cells"]}|{a["cells"]/count:.2%}|'
                     + (f'{a["hits"]}/{a["n"]}' if a["n"] else "—") + f'|{_ci(a)}|{_num(a["mean_G"])}|')
    lines += ["", "各范围可重叠。状态未知包括未充分评价或没有成功见证的区域，不能当成已证不可达。"
              "地图左侧为拟合阶段的见证目标数和评估前状态，右侧为独立评价。灰底横线表示没有相应观测。", "",
              "## 代际采纳与计算成本", "",
              f"候选模型与父模型同场景对照，要求命中数不降且平均回报严格增加。{strata}"
              "新增物理越限、未完成数或任一拒绝类别增加触发回退。", "",
              "|采集地图|阶段|采纳|候选命中及 G|父模型命中及 G|累计发现格|新增格|采集策略掌握格|飞行次数|耗时 (s)|采纳或回退依据|",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for a, p in zip(history, progress, strict=True):
        g = a["map_generation"]
        link = f'[{g}]({_map_name(g)})' if a["observations"] else "—"
        new, mastered_now = (p["new_witnessed"], p["mastered"]) if a["observations"] else ("—", "—")
        lines.append(f'|{link}|{a["stage"]}|{"是" if a["accepted"] else "否"}|'
                     f'{_score(a["candidate_metrics"])}|{_score(a["parent_metrics"])}|{p["witnessed"]}|'
                     f'{new}|{mastered_now}|{a["flights"]}|{a["seconds"]:.1f}|'
                     + (_text("，".join(a["reasons"])) or "—") + "|")
    lines += ["", "### 逐代复测与保护格样本量", "",
              "观测变化只统计采集学生。退化表示同一格上一次有足够证据时达到掌握标准，本次有新观测且样本量足够，但未再达标。"
              "保护格样本数来自独立的采纳任务。首轮只评价初始学生，不作父子采纳比较。", "",
              "|轮次|首次掌握|重新掌握|实测退化|未复测|学生样本不足|保护格中不足 10 例|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for p in progress:
        counts = [p[f] for f in ("first_mastered","reacquired_mastered","lost_mastered","not_retested","insufficient")]
        values = "|".join("—" if v is None else str(v) for v in counts)
        lines.append(f'|{p["generation"]}|{values}|{len(p["low_n_cells"].split())}/{p["protected_n"]}|')
    stop = {"ROUND_LIMIT": "达到预设 DAgger 代数上限",
            "NO_NEW_COVERAGE_AFTER_GLOBAL_PASS": "全局已遍历全部格，当前采集策略连续至少三代没有新增发现、可靠见证格或掌握进展，且本轮没有换用新学生"}
    lines += ["", f'探索停止依据为 {_text(stop.get(last["stop_reason"], last["stop_reason"]))}。'
              f"代际地图按当时负责采集的学生统计。{collection}"
              "只有重新取得足量观测且低于掌握标准时才计为退化。未复测与样本不足单列。"
              "采纳用的验证案例不计入最终独立面板。", "",
              f'各代合计 {training} 次实际飞行，分代耗时之和为 {fsum(a["seconds"] for a in history):.1f} s。'
              f'另有冻结复核 {refresh} 次，固定面板 {len(cases)} 次，总计 **{total} 次**。'
              f'每千次分代飞行新增 {_num(1000*witnessed/training if training else None)} 个有见证格。'
              f'包含复核和对照的全部预算每千次对应 {1000*mastered/total:.3f} 个最终掌握格。', "",
              "## 统计解释与复核", "",
              f"{panel_note}逐格命中率报告 Wilson 95% 区间，估计格内目标与扰动联合抽样的平均结果。"
              "同一精确目标的扰动成功概率需要多次独立扰动才能估计。无观测时留空。格点之间不插值，也不据此推断完整可达域。", "",
              "整体及子集对格子等权。假设新任务在各格内独立抽样，对命中率及同场景配对差使用保守的 95% Hoeffding 区间。"
              "半宽为取值跨度乘以 √[ln(40)/(2n)]，再将区间限制在变量范围内。"
              "命中率跨度为 1，配对命中差为 2，配对回报差为 10。区间逐项计算，未校正多重比较，"
              "只反映固定策略下的任务抽样，未覆盖重新训练的不确定性。未运行等预算混合采样对照，不能据此判定哪种采样算法更优。", "",
              "[英文论文表](paper_tables.md) · [分组汇总](results.csv) · [配对差值](paired.csv) · [逐格结果](cells.csv) · "
              "[采纳分组](admission.csv) · [逐格复核](coverage.csv) · "
              "[逐任务明细](cases.csv) · [各代数据](generations.csv) · [校验清单](manifest.json)", "",
              scope, ""]
    return "\n".join(lines).encode("utf8")


def _admission_table(history):
    table = []
    for h in history:
        a = h["admission"]
        # JSON receipts sort keys, so always emit rows in a fixed order.
        for group, n in sorted(a["group_counts"].items()):
            scores = h.get("groups", {}).get(group, {})
            p, q = scores.get("parent", {}), scores.get("candidate", {})
            table.append(dict(generation=h["generation"], stage=h["stage"], group=group,
                              n=n, accepted=h["accepted"], parent_hits=p.get("hits"),
                              candidate_hits=q.get("hits"), parent_mean_G=p.get("mean_G"),
                              candidate_mean_G=q.get("mean_G")))
    return table


def _check_center_fit(cells, history, budget):
    count = budget["cells"]
    _check(len(cells) == count and all(set(h["admission"]["protected_counts"]) == set(cells)
                                      for h in history), "center protection mismatch")
    expected = {h["generation"]: budget["fit"] // count for h in history}
    for k, cell in cells.items():
        draws = cell["evidence"]
        _check(cell["core"] and not cell["prior"] and
               Counter(r["generation"] for r in draws) == expected and
               all(r["source"] == "center" and space.locate(r["range_km"], r["speed_mps"]) == k
                   for r in draws), "invalid center fit evidence")


def write(root, experiment, history, state, final, total, *, verify_only=False):
    """Publish one immutable report, or verify a report in place without writing."""
    from .contract import c, SPEC
    root = Path(root)
    dest = root / "report"
    def emit(name, data):
        if verify_only:
            path = dest / name
            _check(not path.is_symlink() and path.read_bytes() == data, f"report changed: {name}")
            return sha256(data).hexdigest()
        return _publish(dest/name, data)

    last = history[-1]
    _check(state["refreshed"] and last["model"] == state["policy_hash"], "unfrozen report")
    cells = state["cells"]
    groups = _sets(cells)
    refresh_n = len(groups["witnessed"]) * SPEC["budgets"]["refresh_per_cell"]
    _check(total == sum(h["flights"] for h in history) + refresh_n + len(final), "flight total")
    frozen = c.read(root/"frozen.json")
    check_history(root, experiment, history, frozen)
    if space.CENTER_ONLY:
        _check_center_fit(cells, history, SPEC["budgets"])
    _check(c.read(root/"refresh.json") == state and set(groups["witnessed"]) == set(last["witnessed"])
           and all(cell["student_n"] == (SPEC["budgets"]["refresh_per_cell"] if cell["witnesses"] else 0)
                   for cell in cells.values()), "stale coverage summary")
    panel = c.read(root/"sealed.json")
    indices, by_method, aliases = _panel(cells, final, panel, frozen)
    methods = list(by_method)
    deployed = methods[-1]
    metrics, paired, cell_table, cases, coverage = _tables(cells, indices, by_method, groups, aliases)
    progress = _progress(history, cells)
    fixed = {a["cell"]: (a["hits"], a["n"]) for a in cell_table if a["method"] == deployed}
    artifacts = {
        "results.csv": _csv(metrics), "paired.csv": _csv(paired), "cells.csv": _csv(cell_table),
        "coverage.csv": _csv(coverage), "admission.csv": _csv(_admission_table(history)),
        "cases.csv": _csv(cases), "generations.csv": _csv(progress),
        "independent.svg": _map(state, fixed=fixed, method=deployed),
        "paper_tables.md": _paper(metrics, paired, deployed),
        "report_zh.md": _report(experiment, history, state, total, groups, progress,
                                 metrics, paired, deployed, cases),
    }
    hashes = {}
    for h in history:
        name = _map_name(h["map_generation"])
        hashes[name] = sha256((dest/name).read_bytes()).hexdigest()
        _check(h["map_sha256"] == hashes[name], "generation map mismatch")
    for name, data in artifacts.items():
        hashes[name] = emit(name, data)
    by_key = sorted(final, key=lambda t: (t["method"], t["case"]["scenario"]["seed"]))
    manifest = dict(schema="adaptive17/report/2", experiment=experiment, policy=last["model"],
                    method=deployed, flights=total, methods=methods, aliases=aliases,
                    cells={key: len(a) for key, a in groups.items()},
                    grid=[a for a in metrics if a["subset"] == "grid"],
                    inputs={k: sha256(_json(d)).hexdigest() for k, d in
                            (("state", state), ("history", history), ("final", by_key), ("frozen", frozen))},
                    files=hashes)
    emit("manifest.json", _json(manifest))
    return manifest
