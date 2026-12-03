"""Run the five frozen full-flight pilot cases with isolated logs and no retry."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time


def run_one(python: Path, source: Path, plan: Path, output: Path, logs: Path,
            case: dict, env: dict) -> dict:
    name = case["case_id"]
    command = [str(python), "-B", str(source / "experiments/conference_evidence/run_experiment.py"),
               "run", "--plan", str(plan), "--case", name, "--out", str(output)]
    t0 = time.monotonic()
    with (logs / (name + ".log")).open("w", encoding="utf-8") as stream:
        stream.write("started_utc=" + datetime.now(timezone.utc).isoformat() + "\n")
        stream.write("command=" + " ".join(command) + "\n")
        stream.flush()
        code = subprocess.run(command, cwd=source, env=env, stdout=stream,
                              stderr=subprocess.STDOUT, check=False).returncode
        stream.write(f"exit_code={code}\n")
        stream.write("finished_utc=" + datetime.now(timezone.utc).isoformat() + "\n")
    case_dir = output / "pilot" / name
    summary = case_dir / "summary.json"
    error = case_dir / "error.json"
    return {"case_id": name, "exit_code": code, "wall_s": time.monotonic() - t0,
            "summary_exists": summary.is_file(), "error_exists": error.is_file(),
            "summary": json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    plan = json.loads(a.plan.read_text(encoding="utf-8"))
    cases = plan["cases"]
    if plan["kind"] != "pilot" or len(cases) != 5 or {c["group"] for c in cases} != set("ABCDE"):
        raise ValueError("Wrong frozen pilot plan")
    if a.workers < 1 or a.workers > 5:
        raise ValueError("workers must be 1..5")
    if a.output.exists():
        raise FileExistsError(f"Refusing existing pilot output: {a.output}")
    a.output.mkdir(parents=True)
    a.logs.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    results = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(run_one, a.python, a.source, a.plan, a.output, a.logs,
                               case, env): case["case_id"] for case in cases}
        for future in as_completed(futures):
            try:
                record = future.result()
            except Exception as exc:
                record = {"case_id": futures[future], "driver_error": repr(exc), "exit_code": None}
            results.append(record)
            print(json.dumps(record, ensure_ascii=False, sort_keys=True), flush=True)
    results.sort(key=lambda r: r["case_id"])
    report = {"schema": "conference-pilot-driver/1", "plan_cases": 5,
              "elapsed_s": time.monotonic() - started, "results": results,
              "process_errors": sum(r.get("exit_code") != 0 or r.get("error_exists", False) for r in results),
              "scientific_successes": sum(bool(r.get("summary") and r["summary"].get("completed")) for r in results)}
    (a.logs.parent / "pilot_driver_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, sort_keys=True), flush=True)
    if report["process_errors"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
