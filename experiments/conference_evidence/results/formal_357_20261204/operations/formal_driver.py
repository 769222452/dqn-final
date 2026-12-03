"""Schedule frozen 357 full flights with case-level resume and no implicit retry."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def inspect_case(output: Path, case: dict, source_manifest: dict, blocked: Path) -> str:
    name = case["case_id"]
    case_dir = output / "full" / name
    if (blocked / (name + ".json")).exists():
        return "blocked"
    if not case_dir.exists():
        return "pending"
    summary = case_dir / "summary.json"
    identity = case_dir / "identity.json"
    if not summary.is_file() or not identity.is_file() or (case_dir / "error.json").exists():
        return "blocked"
    s = json.loads(summary.read_text(encoding="utf-8"))
    i = json.loads(identity.read_text(encoding="utf-8"))
    if s.get("case_id") != name or s.get("group") != case["group"]:
        raise ValueError(f"Existing case summary identity differs: {name}")
    if i.get("source_commit") != source_manifest["commit"] or i.get("case") != case:
        raise ValueError(f"Existing case source/case identity differs: {name}")
    file_hashes = source_manifest["file_sha256"]
    if any(file_hashes.get(path) != value for path, value in i["file_sha256"].items()):
        raise ValueError(f"Existing case source file hashes differ: {name}")
    return "completed"


def run_one(python: Path, source: Path, plan: Path, output: Path, logs: Path,
            blocked: Path, case: dict, env: dict, timeout_s: int) -> dict:
    name = case["case_id"]
    command = [str(python), "-B", str(source / "experiments/conference_evidence/run_experiment.py"),
               "run", "--plan", str(plan), "--case", name, "--out", str(output)]
    started = time.monotonic()
    timed_out = False
    with (logs / (name + ".log")).open("w", encoding="utf-8") as stream:
        stream.write("started_utc=" + utc() + "\n")
        stream.write("command=" + " ".join(command) + "\n")
        stream.flush()
        try:
            process = subprocess.Popen(command, cwd=source, env=env, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                stream.write(f"OPERATIONAL_TIMEOUT_S={timeout_s}\n")
                stream.flush()
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                code = process.returncode
        except Exception as exc:
            code = None
            stream.write("PROCESS_LAUNCH_ERROR=" + repr(exc) + "\n")
        stream.write(f"exit_code={code}\nfinished_utc={utc()}\n")
    case_dir = output / "full" / name
    summary = case_dir / "summary.json"
    error = case_dir / "error.json"
    record = {"case_id": name, "exit_code": code, "timed_out": timed_out,
              "wall_s": time.monotonic() - started, "summary_exists": summary.is_file(),
              "error_exists": error.is_file(), "finished_utc": utc()}
    if summary.is_file():
        s = json.loads(summary.read_text(encoding="utf-8"))
        record.update({"scientific_stop": s.get("stop"), "t_end_s": s.get("t_end_s"),
                       "completed": s.get("completed")})
    if code != 0 or timed_out or error.is_file() or not summary.is_file():
        write_json(blocked / (name + ".json"), record)
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--source-manifest", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--attempt", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--case-timeout-s", type=int, default=19800)
    ap.add_argument("--launch-until-s", type=int, default=64800)
    a = ap.parse_args()
    if not (1 <= a.workers <= 32 and 3600 <= a.case_timeout_s <= 19800 and
            0 < a.launch_until_s <= 64800):
        raise ValueError("Operational budgets exceed frozen 32-CPU/24-h allocation")
    plan = json.loads(a.plan.read_text(encoding="utf-8"))
    manifest = json.loads(a.source_manifest.read_text(encoding="utf-8"))
    cases = plan["cases"]
    if plan["kind"] != "full" or len(cases) != 357 or len({c["case_id"] for c in cases}) != 357:
        raise ValueError("Expected 357 immutable formal cases")
    if os.environ.get("CONFERENCE_SOURCE_COMMIT") != manifest["commit"]:
        raise ValueError("Source commit environment differs from archive manifest")
    a.root.mkdir(parents=True, exist_ok=True)
    output, blocked = a.root / "results", a.root / "blocked"
    output.mkdir(exist_ok=True)
    blocked.mkdir(exist_ok=True)
    a.attempt.mkdir(parents=True, exist_ok=False)
    logs = a.attempt / "logs"
    logs.mkdir()
    lock = (a.root / "driver.lock").open("w")
    import fcntl  # Linux allocation only; keep case-state checks testable on Windows.
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Another formal driver is active") from exc
    states = {c["case_id"]: inspect_case(output, c, manifest, blocked) for c in cases}
    pending = [c for c in cases if states[c["case_id"]] == "pending"]
    initial_completed = sum(v == "completed" for v in states.values())
    initial_blocked = sum(v == "blocked" for v in states.values())
    if initial_blocked:
        print(f"Existing blocked/partial cases: {initial_blocked}; they will never be rerun automatically", flush=True)
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    started = time.monotonic()
    cursor = 0
    failures = 0
    active = {}
    records = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        while True:
            elapsed = time.monotonic() - started
            while (cursor < len(pending) and len(active) < a.workers and
                   elapsed < a.launch_until_s and failures == 0):
                case = pending[cursor]
                cursor += 1
                future = pool.submit(run_one, a.python, a.source, a.plan, output, logs,
                                     blocked, case, env, a.case_timeout_s)
                active[future] = case["case_id"]
            if not active:
                break
            done, _ = wait(active, timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                name = active.pop(future)
                try:
                    record = future.result()
                except BaseException as exc:
                    record = {"case_id": name, "driver_error": repr(exc), "exit_code": None}
                    write_json(blocked / (name + ".json"), record)
                records.append(record)
                with (a.attempt / "case_events.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                print(json.dumps(record, ensure_ascii=False, sort_keys=True), flush=True)
                if record.get("exit_code") != 0 or record.get("error_exists") or not record.get("summary_exists"):
                    failures += 1
    final = {c["case_id"]: inspect_case(output, c, manifest, blocked) for c in cases}
    completed = sum(v == "completed" for v in final.values())
    blocked_count = sum(v == "blocked" for v in final.values())
    unstarted = sum(v == "pending" for v in final.values())
    status = ("COMPLETE" if completed == 357 else
              "BLOCKED_CASES" if blocked_count else "NEEDS_CONTINUATION")
    report = {"schema": "conference-formal-driver/1", "status": status,
              "source_commit": manifest["commit"], "plan_cases": 357,
              "initial_completed": initial_completed, "initial_blocked": initial_blocked,
              "new_launched": cursor, "new_records": len(records), "new_process_errors": failures,
              "completed_cases": completed, "blocked_cases": blocked_count,
              "unstarted_cases": unstarted, "elapsed_s": time.monotonic() - started,
              "case_timeout_s": a.case_timeout_s, "launch_until_s": a.launch_until_s,
              "workers": a.workers, "finished_utc": utc()}
    write_json(a.attempt / "driver_summary.json", report)
    write_json(a.root / "latest_driver_summary.json", report)
    print(json.dumps(report, sort_keys=True), flush=True)
    if blocked_count:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
