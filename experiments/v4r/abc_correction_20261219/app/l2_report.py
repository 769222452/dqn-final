"""Two-arm L2 development audit with matched five-target group resampling."""

from collections import Counter
import itertools
import numpy as np

from . import balanced, fitting, paired_evidence, report
from .batches import atom, save, read_rows
from .contract import LABEL, P, check, read, file_sha256, content_hash
from .weighting import Projection

ARMS = ("fixed", "morph")
BANDS = ("core", "edge", "explore")


def stratified(rows, cases, bands):
    """Apply annotations to temporary copies only, never to controller inputs."""
    annotated = [dict(c, support_band=bands[c["case_id"]]) for c in cases]
    check(all(c["support_band"] in BANDS for c in annotated), "unknown L2 support band")
    return balanced.scores(rows, annotated)


def check_groups(cases):
    """Require 40 disjoint complete K5 blocks, each pair sharing one disturbance field."""
    check(len(cases) == 800, "expected full development denominator")
    fields, targets = set(), set()
    for start in range(0, len(cases), 20):
        group = cases[start:start+20]
        edges, vertices = set(), set()
        for a, b in zip(group[::2], group[1::2], strict=True):
            seed = a["scenario"]["seed"]
            check(seed not in fields and a["scenario"] == b["scenario"], "repeated or split field")
            fields.add(seed)
            pair = frozenset((c["target"]["range_km"], c["target"]["speed_mps"]) for c in (a, b))
            vertices.update(pair)
            edges.add(pair)
        check(len(vertices) == 5 and vertices.isdisjoint(targets) and
              edges == set(map(frozenset, itertools.combinations(vertices, 2))),
              "invalid crossed development block")
        targets.update(vertices)


def paired(fixed, morph, cases, smoke=False):
    """The same draw indexes both arms, hit difference and return difference."""
    ids = [c["case_id"] for c in cases]
    check(len(ids) == len(set(ids)) > 0 and
          all([r["case_id"] for r in rows] == ids for rows in (fixed, morph)), "unpaired task list")
    for rows in (fixed, morph):
        check(all(type(r["hit"]) is bool and np.isfinite(r["G"]) for r in rows),
              "invalid paired outcome")
    f, m = [np.asarray([(r["hit"], r["G"]) for r in rows], dtype=float) for rows in (fixed, morph)]
    delta = m-f
    stats = dict(n=len(ids), both_hit=int((m[:, 0]*f[:, 0]).sum()),
                 neither_hit=int(((1-m[:, 0])*(1-f[:, 0])).sum()),
                 gains=int((delta[:, 0]>0).sum()), losses=int((delta[:, 0]<0).sum()),
                 net_hits=int(delta[:, 0].sum()), delta_hit=float(delta[:, 0].mean()),
                 delta_G=float(delta[:, 1].mean()), hit_ci=None, G_ci=None)
    if smoke:
        return stats
    check_groups(cases)
    means = delta.reshape(40, 20, 2).mean(axis=1)
    seed, n = P["bootstrap_seed"], P["bootstrap_replicates"]
    idx = np.random.default_rng(seed).integers(40, size=(n, 40))
    hit, ret = np.percentile(means[idx].mean(axis=1), [2.5, 97.5], axis=0).T.tolist()
    return dict(stats, hit_ci=hit, G_ci=ret, confidence=0.95, groups=40,
                cases_per_group=20, replicates=n, bootstrap_seed=seed)


def check_point(root, meta, design, arm, selection):
    """Replay collected labels, weights, fitted checkpoint metadata and metric values."""
    d = root / arm
    agg = fitting.Aggregate(arm == "morph", meta, design["holdout"])
    previous = None
    cases = design["train"][0]
    ngen = selection["generation"]
    check(selection["profile"] == meta["design"]["plan"]["profile"] and
          1 <= ngen <= design["manifest"]["rounds"] and selection["test_used"] is False,
          "unsupported selection")
    for i in range(ngen + int(selection["stop"] == "NO_NOVEL_LABELS")):
        folder = d / fitting.rname(i)
        seq = read_rows(d, fitting.rname(i), LABEL, cases, meta, previous)
        check((folder / "effective_weights.json").is_file() and (folder / "label_summary.json").is_file(),
              "missing label evidence")
        agg.add(d, i, seq, cases, previous)
        if i == ngen:
            w = Projection(agg.samples, agg.visit_keys, agg.groups, agg.st,
                           agg.targets, agg.held, i + 1).ledger
            check(w == read(folder / "effective_weights.json") and w["new_fit_labels"] == 0,
                  "incorrect data exhaustion")
            continue
        n = i+1
        check(fitting.model_path(d, n).is_file() and (d / f"correction_{n:02d}.json").is_file(),
              "missing candidate")
        model, counts = agg.fit(d, n)
        # Full development receipts, binding, ordering and policy verified again by report.trace.
        dev = [paired_evidence.strict_json(line) for line in
               (d / fitting.dname(n) / "flights.jsonl").read_text(encoding="utf8").splitlines()]
        computed = fitting.metrics(d, agg, i, previous, previous, model, counts, seq, dev)
        computed["gate_worker_seconds"] = (sum(
            read(d / f"{stage}_v{n:02d}" / "index.json")["timing"]["worker_seconds"]
            for stage in ("parent", "candidate")) if i else 0.0)
        rec = read(d / f"generation_{n:02d}.json")
        check(all(rec[k] == v for k, v in computed.items()), "metric replay mismatch")
        previous = model
    retained, info = report.trace(root, meta, design, arm, selection)
    best_n = selection["best_development"]["generation"]
    best = [paired_evidence.strict_json(line) for line in
            (d / fitting.dname(best_n) / "flights.jsonl").read_text(encoding="utf8").splitlines()]
    return {"current": retained, "best_development": best}, info


def finalize(root, meta, design, selected):
    check(set(selected) == set(ARMS) and meta["variant"] == "balanced" and
          meta["test_access"] is False and meta["design"] == design["manifest"], "wrong experiment")
    profile = meta["design"]["plan"]["profile"]
    smoke = profile == "smoke"
    dev = design["dev"]
    check(profile in ("smoke", "full") and len(dev) == (4 if smoke else 800), "incorrect development set")
    data, details = {}, {}
    for arm in ARMS:
        data[arm], details[arm] = check_point(root, meta, design, arm, selected[arm])
    lines = [
        "# L2 固定构型与允许变构的配对开发评价", "",
        "两组均从种子 17 开始。首轮由教师采集，此后由最新学生采集。独立采纳批次决定保留版本。"
        "开发集参与停止与最佳代选取，以下均为描述性比较，未运行最终测试。", "",
        "|组别|训练代数|停止原因|采纳次数|保留代|开发最佳代|",
        "|---|---:|---|---:|---:|---:|",
    ]
    for arm, label in zip(ARMS, ("固定", "变构")):
        s = selected[arm]
        lines.append(f"|{label}|{s['generation']}|{s['stop']}|{details[arm]['decisions'].get('ACCEPT',0)}|"
                     f"{s['current']['generation']}|{s['best_development']['generation']}|")
    if smoke:
        lines.extend(["", "小规模流程检查不估计泛化性能或置信区间。"])
    else:
        lines.extend(["", "两种策略逐例配对，按 40 个五目标交叉组重采样，保留同一目标与扰动的依赖。"
                      "区间仅反映这一训练种子下的开发集抽样差异。"])
    comparisons = {}
    for key, title in (("current", "采纳后保留策略"), ("best_development", "各自开发最佳策略")):
        arms = [data[a][key] for a in ARMS]
        diff = paired(*arms, dev, smoke)
        stats = {}
        lines.extend(["", "## "+title, "",
                      "|构型|命中|平均回报|核心层|边界层|探索层|认证拒绝|真实越限|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for arm, label, rows in zip(ARMS, ("固定", "变构"), arms):
            summary = stratified(rows, dev, design["bands"])
            measures = paired_evidence.stratum_summary(rows)
            cats = measures["failure_categories"]
            stats[arm] = dict(pointer=selected[arm][key], outcomes=measures, support=summary,
                              mean_switches=sum(r["n_switches"] for r in rows)/len(rows))
            bands = [summary["bands"].get(b) for b in BANDS]
            cells = "|".join(f"{b['hits']}/{b['n']}" if b else "—" for b in bands)
            lines.append(f"|{label}|{summary['hits']}/{len(rows)}|{measures['mean_G']:.6f}|{cells}|"
                         f"{cats.get('CERTIFICATION_REJECTED',0)}|{cats.get('PHYSICAL_CONSTRAINT_VIOLATION',0)}|")
        comparisons[key] = dict(arms=stats, morph_minus_fixed=diff)
        lines.extend(["", f"仅变构命中 {diff['gains']} 例，仅固定命中 {diff['losses']} 例。"
                      f"变构减固定净命中差为 {diff['net_hits']:+d} 例。"])
        if not smoke:
            lo, hi = diff["hit_ci"]
            a, b = diff["G_ci"]
            lines.append(f"命中率差 {100*diff['delta_hit']:+.2f} 个百分点，95% 区间 [{100*lo:.2f}, {100*hi:.2f}]。"
                         f"平均回报差 {diff['delta_G']:+.5f}，95% 区间 [{a:.5f}, {b:.5f}]。")
    save(root / "paired_development.json",
         dict(experiment=meta["id"], profile=profile, seed=meta["seed"], arms=details,
              comparisons=comparisons, development_sha256=content_hash(dev),
              test_used=False, descriptive_only=True))
    atom(root / "report_ZH.md", ("\n".join(lines)+"\n").encode())
    return sum(s["cases_run"] for s in details.values())


def verify(root, meta, design):
    root = root.resolve()
    done = read(root / "done.json")
    check(done["status"] == "COMPLETE" and done["experiment"] == meta["id"] and
          done["test_used"] is False and read(root / "identity.json") == meta and
          read(root / "cohorts.json") == design, "identity mismatch")
    check(not list(root.rglob("errors")), "worker error")
    for k, h in done["files"].items():
        path = (root / k).resolve()
        check(path.is_relative_to(root) and file_sha256(path) == h, "artifact changed")
    check(finalize(root, meta, design, done["selected"]) == done["flights"] ==
          sum(len(list((root / arm).glob("*/records/*.json.gz"))) for arm in ARMS),
          "incomplete trajectories")
    print("L2_PAIRED_VERIFIED", done["experiment"], done["flights"], flush=True)
