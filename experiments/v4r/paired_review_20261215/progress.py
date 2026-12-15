"""Read-only status of the frozen 2026-12-15 wide-pair logs, including restarts.

Run python progress.py FOLDER. This reports the observed rows, never a completion
certificate. Exit codes are 0 for a readable snapshot, 1 for recorded engineering
errors, and 2 for invalid or truncated input. No exception text is printed.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys


EXPERIMENT = "6a0c48edbbc3531602b784fd47397c11df123f5353232f5db9fb3b78c02c1dd0"
CASES_SHA256 = "70e07e648b16207fdb89ce7af47c69e98047be35fb4429f33f31ea65d4639167"
MODELS = {
    "fixed": "d4c20a743a1232c973051f46177f49aed84204ab680bfaa4f8ffd7673cf90604",
    "morph": "d93f8efaca73407d32ed24ac7894898e01bdb12eee006bcd31d7b4c3b1ebfcc5",
}
PANELS = {"grid": 2501, "dense": 2499}
TOTAL = sum(PANELS.values())


class PartialLineError(ValueError):
    """The writer has not committed the last row with a newline."""


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _unique(items):
    result = {}
    for key, value in items:
        _require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _finite(token):
    number = float(token)
    _require(math.isfinite(number), "nonfinite number")
    return number


def _parse(raw, where):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                          parse_float=_finite, parse_constant=_finite)
    except (ValueError, RecursionError):
        raise ValueError(f"{where} invalid JSON") from None


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def _bindings(folder):
    cases = None
    for base in (folder, folder / "results", folder / "wide"):
        identity = base / "identity.json"
        if identity.exists():
            meta = _parse(identity.read_bytes(), "identity")
            _require(isinstance(meta, dict) and meta.pop("id", None) == EXPERIMENT
                     and hashlib.sha256(_canonical(meta)).hexdigest() == EXPERIMENT,
                     "wrong experiment identity")
        path = base / "cases.json"
        if path.exists():
            cases = _parse(path.read_bytes(), "manifest")
            _require(hashlib.sha256(_canonical(cases)).hexdigest() == CASES_SHA256,
                     "wrong manifest")
    return cases


def _count(value):
    return type(value) is int and value >= 0


def _validate(r, cases):
    site, method = r.get("site"), r.get("method")
    _require(_count(site) and site < TOTAL and _count(r.get("rep")) and r["rep"] == 0
             and r.get("case_id") == f"wide_{site:04d}_W"
             and r.get("scenario_id") == f"L2_{120000 + site}"
             and r.get("experiment", EXPERIMENT) == EXPERIMENT, "wrong case or experiment")
    _require(isinstance(method, str) and method in MODELS and r.get("model_sha256") == MODELS[method]
             and isinstance(r.get("trace_sha256"), str) and re.fullmatch("[a-f0-9]{64}", r["trace_sha256"]),
             "wrong model or trace hash")
    grid = site < PANELS["grid"]
    _require(r.get("panel") == ("grid" if grid else "dense")
             and (r.get("zone") in ("both", "fixed_only", "morph_only") or grid and r.get("zone") == "outside"),
             "wrong panel or zone")
    for name in ("target_range_km", "target_speed_mps", "range_km", "V_end", "h_end",
                 "dD_km", "dV_mps", "min_margin", "G", "t_end", "wall_s", "inference_s"):
        _require(type(r.get(name)) in (float, int) and abs(r[name]) <= sys.float_info.max,
                 "missing or invalid numeric field")
    d, v = r["target_range_km"], r["target_speed_mps"]
    _require(1500 <= d <= 2700 and 1050 <= v <= 1850 and
             (not grid or (d, v) == (1500 + site // 41 * 20, 1050 + site % 41 * 20)),
             "wrong coordinates")
    if cases is not None:
        case = cases[site]
        _require(r["zone"] == case["zone"] and
                 (d, v) == (case["target"]["range_km"], case["target"]["speed_mps"]),
                 "manifest mismatch")
    _require(_count(r.get("n_switches")) and (method != "fixed" or r["n_switches"] == 0)
             and _count(r.get("ocp_attempts")) and r["wall_s"] >= 0 and r["inference_s"] >= 0,
             "invalid counts or timing")
    if "oracle_solver_calls" in r:
        calls = r["oracle_solver_calls"]
        _require(isinstance(calls, dict) and set(calls) == {"pre", "post"}
                 and all(map(_count, calls.values())), "invalid solver counts")
    dx, dv = r["range_km"] - d, r["V_end"] - v
    _require(abs(dx - r["dD_km"]) <= 1e-7 and abs(dv - r["dV_mps"]) <= 1e-7,
             "inconsistent terminal errors")
    reason, t = r.get("reason"), r["t_end"]
    _require(isinstance(reason, str) and 0 <= t <= 1200 and t % 3 == 0
             and (reason != "END" or t == 1200), "invalid terminal reason or time")
    hit = reason == "END" and abs(dx) <= 5 and abs(dv) <= 25
    physical = reason == "TRUTH_VIOLATION"
    expected = {
        "END": "COMPLETED_HIT" if hit else "COMPLETED_MISS",
        "TRUTH_VIOLATION": "PHYSICAL_CONSTRAINT_VIOLATION",
        "NOT_CERTIFIED": "CERTIFICATION_REJECTED",
        "OUT_OF_DOMAIN:DomainExit": "AERODYNAMIC_MODEL_DOMAIN_EXIT",
    }.get(reason)
    if reason.startswith("EXECUTION_REFUSED:"):
        expected = "EXECUTION_REJECTED"
    _require(expected and r.get("failure_category") == expected and r.get("hit") is hit
             and r.get("physical_violation") is physical and (r["min_margin"] < -1e-7) == physical,
             "invalid or contradictory outcome")
    score = -4
    if reason == "END":
        score = 1 if hit else -min(3, 0.5 * math.log2(max(1, math.hypot(dx / 5, dv / 25))))
    _require(abs(score - r["G"]) <= 1e-8, "inconsistent score")


def load_progress(folder: Path) -> list[dict]:
    """Read first occurrences in numeric job order, then file order. Require a newline per row."""
    folder = Path(folder)
    cases = _bindings(folder)
    jobs = []
    for path in folder.iterdir():
        if path.match("progress-*.jsonl"):
            match = re.fullmatch(r"progress-([1-9][0-9]{0,19})\.jsonl", path.name)
            _require(match and path.is_file(), "invalid progress filename")
            jobs.append((int(match[1]), path))
    rows, assignments, traces = {}, {}, set()
    for job, path in sorted(jobs):
        local = set()
        with path.open("rb") as stream:
            for n, raw in enumerate(stream, 1):
                where = f"job {job} line {n}"
                if not raw.endswith(b"\n"):
                    raise PartialLineError(f"{where} partial final line")
                r = _parse(raw, where)
                _require(isinstance(r, dict), f"{where} expected object")
                try:
                    _validate(r, cases)
                except ValueError as exc:
                    raise ValueError(f"{where} {exc}") from None
                key = r["case_id"], r["method"]
                _require(key not in local, f"{where} duplicate within job")
                local.add(key)
                if key in rows:
                    _require(_canonical(rows[key]) == _canonical(r), f"{where} conflicting resumed row")
                    continue
                assignment = (r["zone"], r["target_range_km"], r["target_speed_mps"])
                _require(assignments.setdefault(key[0], assignment) == assignment, f"{where} wrong pairing")
                _require(r["trace_sha256"] not in traces, f"{where} duplicate trace")
                traces.add(r["trace_sha256"])
                rows[key] = r
    return list(rows.values())


def _errors(folder):
    counts = Counter()
    for base, pattern, source in ((folder, "error-*.json", "driver"),
                                  (folder / "results" / "errors", "*.json", "worker")):
        if not base.exists():
            continue
        for path in base.iterdir():
            if not path.match(pattern):
                continue
            obj = _parse(path.read_bytes(), "error record")
            _require(isinstance(obj, dict) and obj.get("experiment", EXPERIMENT) == EXPERIMENT
                     and any(isinstance(obj.get(k), str) and obj[k].strip() for k in ("error", "traceback")),
                     "invalid engineering error record")
            counts[source] += 1
    # Tracebacks, filenames and even exception messages can contain secrets.
    return dict(counts)


def _arm(rows):
    measured = [r["oracle_solver_calls"] for r in rows if "oracle_solver_calls" in r]
    return dict(rows=len(rows), categories=dict(Counter(r["failure_category"] for r in rows)),
                ocp_attempt_events=sum(r["ocp_attempts"] for r in rows),
                rows_with_solver_counts=len(measured),
                solver_calls=({k: sum(v[k] for v in measured) for k in ("pre", "post")}
                              if measured and len(measured) == len(rows) else None))


def _panel(rows, total):
    groups = defaultdict(dict)
    for r in rows:
        groups[r["site"]][r["method"]] = r["hit"]
    pairs = Counter((p["fixed"], p["morph"]) for p in groups.values() if len(p) == 2)
    return dict(planned_pairs=total, observed_rows=len(rows), paired=pairs.total(),
                unpaired_by_method={k: sum(len(p) == 1 and k in p for p in groups.values()) for k in MODELS},
                unseen=total - len(groups), both_hit=pairs[True, True], neither_hit=pairs[False, False],
                fixed_only_hit=pairs[True, False], morph_only_hit=pairs[False, True])


def status(folder: Path) -> dict:
    """Summarize all observed arms separately from the paired-only contingency tables."""
    rows = load_progress(folder)
    errors = _errors(Path(folder))
    state = ("ENGINEERING_ERROR" if errors else "NO_PROGRESS" if not rows else
             "FULL_LOG_UNVERIFIED" if len(rows) == 2 * TOTAL else "PARTIAL")
    panels = {k: _panel([r for r in rows if r["panel"] == k], n) for k, n in PANELS.items()}
    return dict(status=state, engineering_error_files=errors, all_pairs=_panel(rows, TOTAL),
                panels=panels, observed_arms={k: _arm([r for r in rows if r["method"] == k]) for k in MODELS})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    try:
        result = status(args.folder)
    except PartialLineError as exc:
        print(f"{exc}. No status published.", file=sys.stderr)
        return 2
    except (OSError, ValueError, OverflowError, RecursionError):
        print("Invalid or incomplete progress input. No status published.", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 1 if result["engineering_error_files"] else 0


if __name__ == "__main__":
    sys.exit(main())
