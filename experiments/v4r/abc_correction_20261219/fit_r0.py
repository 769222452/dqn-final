"""One offline correction refit from the audited ABC teacher archive. No flights."""

import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np

import launch
from app import contract as c, head_panel as h, correction as cr, batches as b, cohorts

ARCHIVE = "1c819f3097500e247d07c30dd5a0dfbbce7f2efe99e6973957f20a3deacb719d"


def dataset(path, model):
    data = c.read(path)
    c.check(
        data.pop("sha256") == ARCHIVE == c.content_hash(data)
        and data["source"] == model["sha256"]
        and data["index"] == model["fit_identity"]["plan_data"][0]["index_sha256"],
        "R0 export changed",
    )
    cases, held = cohorts.fit_block()
    c.check(
        held == model["holdout_scenarios"] and len(cases) == len(data["rows"]) == 800, "R0 fold drift"
    )
    view = SimpleNamespace(samples=[], statuses=[], targets=[], groups=[])
    for case, (name, rows) in zip(cases, data["rows"], strict=True):
        c.check(name == case["case_id"], "R0 case order changed")
        if len(rows) < 2:
            continue
        x, raw, y, status = map(np.asarray, zip(*rows, strict=True))
        view.samples.append(("r0_" + name, x, raw))
        view.statuses.append(status)
        view.targets.append(y)
        view.groups.append(name.rsplit("_", 1)[0])
    return cr.examples(view, set(held), True)


def run(path, out):
    baseline = h.reference_models(launch.BASE / "evidence")["11"]["head_pair"][1]
    parts = dataset(path, baseline)
    _, before = cr.apply_loss(baseline, parts, True, cr.UNIFORM)
    model, after = cr.apply_loss(baseline, parts, True, cr.CHANGED)
    for key in (
        "plan_head",
        "plan_diagnostics",
        "obs_mean",
        "obs_std",
        "delta",
        "phases",
        "bounds",
        "holdout_scenarios",
    ):
        c.check(model[key] == baseline[key], "unexpected change " + key)
    screen = cr.accepts_screen(before, after)
    summary = dict(
        rule=cr.protocol(cr.CHANGED),
        archive=ARCHIVE,
        code=c.file_sha256(Path(cr.__file__)),
        driver=c.file_sha256(Path(__file__)),
        reference=baseline["sha256"],
        candidate=model["sha256"],
        before=before,
        after=after,
        held_screen_passed=screen,
        adopted=False,
        formal_test=False,
    )
    b.save(out / "policy_changed_x2.json", model)
    b.save(out / "screen.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.archive, args.out)
