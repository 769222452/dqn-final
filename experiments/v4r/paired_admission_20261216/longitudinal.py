"""Fixed-development learning curves. No gate comparisons or model selection here."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from copy import deepcopy
from pathlib import Path

from target_rl.plan_identity import content_hash
from target_rl.v4r.paired_evidence import strict_json

from .admission import _index, _summary


def _band(c):
    if "scenario" not in c:
        return "unavailable"  # Compact manifests can omit the whole scenario.
    if not isinstance(c["scenario"], dict):
        raise ValueError("invalid scenario manifest")
    dv = c["scenario"].get("dv")
    if type(dv) not in (int, float) or not math.isfinite(dv):
        raise ValueError("missing or invalid initial offset")
    return "negative" if dv < 0 else "nonnegative"


def _counts(items, transition):
    stats = _summary(items)
    stats.update(stats.pop("failure_counts"))
    stats["scenarios"] = len({r["scenario_id"] for r in items})
    stats["ever_hit"] = sum(r["ever_hit"] for r in items)
    stats["never_hit"] = stats["n"] - stats["ever_hit"]
    stats["first_time"] = sum(r["event"] == "first_time" for r in items)
    for name in ("recovered", "lost", "kept", "neither"):
        stats[name] = sum(r["event"] == name for r in items) if transition else None
    stats["gains"] = stats["first_time"] + stats["recovered"] if transition else None
    stats["net"] = stats["gains"] - stats["lost"] if transition else None
    for suffix, lo, hi in (("1_2", 1, 2), ("3_5", 3, 5), ("6plus", 6, math.inf)):
        group = [r for r in items if lo <= r["streak_before"] <= hi]
        stats["previous_hits_" + suffix] = len(group) if transition else None
        stats["lost_" + suffix] = sum(not r["hit"] for r in group) if transition else None
    return stats


def _csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


class DevelopmentLedger:
    """Pair by full manifest. Count streaks over distinct selection updates only.

    Input rows already passed the scientific evidence checks in report.trace or
    replay.replay. Keep only the outcome fields needed for a small audit file.
    """

    def __init__(self, cases, *, experiment, arm, track_current=True):
        self.digest = content_hash(cases)
        self.manifest = {r["case_id"]: r for r in _index(deepcopy(cases))}
        bands = {_band(c) for c in self.manifest.values()}
        if "unavailable" in bands and len(bands) != 1:
            raise ValueError("partial initial offset coverage")
        if any("cross_group_id" in c for c in cases):
            raise ValueError("cannot track crossed fitting cases as development")
        self.context = dict(experiment=experiment, arm=arm, cohort_sha256=self.digest)
        self.history = {"candidate": {}}
        if track_current:
            self.history["current"] = {}
        self.current = None
        self.generation = 0
        self.progress = []
        self.cases = []
        self.last = {}

    def add(self, rows, *, generation, cohort_sha256, model_sha256, current_generation=None):
        if cohort_sha256 != self.digest:
            raise ValueError("development cohort changed")
        if type(generation) is not int or generation != self.generation + 1:
            raise ValueError("missing or repeated generation")
        if not isinstance(model_sha256, str) or not model_sha256:
            raise ValueError("missing model identity")
        if "current" in self.history:
            if type(current_generation) is not int or current_generation not in (
                generation,
                self.current,
            ):
                raise ValueError("invalid retained checkpoint")
        elif current_generation is not None:
            raise ValueError("no admission history expected")
        ordered = _index(rows, self.manifest)
        for r in ordered:
            c = self.manifest[r["case_id"]]
            target = c.get("target", {})
            if (
                ("target" in r and r["target"] not in (target, target.get("name")))
                or any(
                    key in r and r[key] != target.get(field)
                    for key, field in (
                        ("target_id", "name"),
                        ("target_range_km", "range_km"),
                        ("target_speed_mps", "speed_mps"),
                    )
                )
                or any(key in r and r[key] != value for key, value in self.context.items())
                or r.get("model_sha256", model_sha256) != model_sha256
                or r.get("controller", {}).get("policy_sha256", model_sha256) != model_sha256
            ):
                raise ValueError("target or model mismatch")
        self.generation = generation
        self._update("candidate", ordered, model_sha256)
        if current_generation == generation:
            self._update("current", ordered, model_sha256)
        elif current_generation is not None:
            # No new development evaluation of the retained parent. Reference the
            # original model instead of duplicating its cases or extending streaks.
            self._update("current", None, self.last["current"]["model_sha256"])
        self.current = current_generation

    def _update(self, line, rows, model):
        previous = self.history[line]
        reused = rows is None
        version = self.current if reused else self.generation
        base = dict(
            **self.context,
            timeline=line,
            generation=self.generation,
            model_generation=version,
            model_sha256=model,
            reused=reused,
        )
        items = {}
        if reused:
            items = {
                k: dict(r, streak_before=r["streak"], event="retained") for k, r in previous.items()
            }
        else:
            for row in rows:
                key, hit = row["case_id"], row["hit"]
                prev = previous.get(key, {})
                before, ever = prev.get("streak", 0), prev.get("ever_hit", False)
                if hit:
                    event = "kept" if before else "recovered" if ever else "first_time"
                else:
                    event = "lost" if before else "neither" if previous else "initial_miss"
                item = dict(
                    case_id=key,
                    scenario_id=row["scenario_id"],
                    stratum=key[-1],
                    dv_group=_band(self.manifest[key]),
                    hit=hit,
                    G=row["G"],
                    failure_category=row["failure_category"],
                    event=event,
                    streak_before=before,
                    streak=before + 1 if hit else 0,
                    ever_hit=ever or hit,
                )
                items[key] = item
                self.cases.append(dict(**base, **item))
        self.history[line] = items
        groups = {}
        for r in items.values():
            for layer in ("all", r["stratum"]):
                for band in ("all", r["dv_group"]):
                    groups.setdefault((layer, band), []).append(r)
        for (layer, band), members in sorted(groups.items()):
            stats = _counts(members, bool(previous) and not reused)
            if reused:
                stats["first_time"] = None
            result = dict(**base, stratum=layer, dv_group=band, **stats)
            self.progress.append(result)
            if layer == band == "all":
                self.last[line] = result

    def tables(self):
        if not self.generation:
            raise ValueError("empty development history")
        return {
            "development_progress.csv": _csv(self.progress),
            "development_cases.csv": _csv(self.cases),
        }


def historical(archive, manifest, out):
    """Read the frozen seed-17 archive. Neither arm sealed generation ten."""
    from . import replay

    archive, out = Path(archive).resolve(), Path(out).resolve()
    if out.is_relative_to(archive) or out.exists():
        raise ValueError("use a new output directory outside the archive")
    cases = strict_json(Path(manifest).read_text(encoding="utf8"))
    if content_hash(cases) != replay.COHORTS["dev"]:
        raise ValueError("wrong historical development cohort")
    summary = replay.replay(archive)
    files = replay._export(archive)
    batches = {(b["arm"], b["index"]): b for b in files["meta"]["batches"] if b["split"] == "dev"}
    ids = replay._cases(files["meta"], "dev")
    tables = {}
    for arm in replay.ARMS:
        ledger = DevelopmentLedger(
            cases, experiment=summary["experiment"], arm=arm, track_current=False
        )
        for result in summary["arms"][arm]["generations"]:
            n = result["generation"]
            rows = replay._rows(files[f"{arm}_development_v{n:02}"], batches[arm, n], ids, False)
            ledger.add(
                rows,
                generation=n,
                cohort_sha256=replay.COHORTS["dev"],
                model_sha256=result["model_sha256"],
            )
        tables[arm] = ledger.tables()
    out.mkdir(parents=True)
    for arm, outputs in tables.items():
        (out / arm).mkdir()
        for name, body in outputs.items():
            (out / arm / name).write_bytes(body)
    (out / "historical_replay.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "manifest", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    historical(**vars(parser.parse_args()))
