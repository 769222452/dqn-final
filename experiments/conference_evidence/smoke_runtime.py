"""One-decision engineering check for each conference experiment mode.

Outputs are explicitly labelled PRECHECK and never enter the scientific plan.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from certified_flight.build import build_flight
from certified_flight.serialization import write_json

from run_experiment import GROUPS, START, policy, runtime


def check(group: str, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    case = dict(GROUPS[group], group=group, offset_h_m=0., offset_V_mps=0.,
                training_seed=17 if group in ("D", "E") else None)
    started = time.perf_counter()
    try:
        cfg = runtime(case)
        env, certifier = build_flight(out / "run", f"PRECHECK_{group}", config=cfg)
        pref = policy(case, env).preference()
        pool = certifier.pool(pref)
        if not pool["mask"].any():
            raise RuntimeError("No certified action at initial state")
        action = int(np.argmax(np.where(pool["mask"], pref, -np.inf)))
        _, done, info = certifier.commit(pool, action)
        fixed_ok = (not case["fixed"] or
                    (info["source_geometry"] == info["target_geometry"] == START and
                     not info["transition_started"]))
        if not fixed_ok:
            raise RuntimeError("Fixed geometry changed")
        result = {"status": "PRECHECK_PASS", "group": group, "t_end_s": env.t,
                  "source_geometry": info["source_geometry"], "target_geometry": info["target_geometry"],
                  "channel": info["channel"], "fixed_ok": fixed_ok, "done": done,
                  "elapsed_s": time.perf_counter() - started}
        write_json(out / "precheck.json", result)
        return result
    except BaseException as exc:
        write_json(out / "precheck_error.json", {"type": type(exc).__name__, "message": str(exc),
                                                   "elapsed_s": time.perf_counter() - started})
        raise


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=tuple(GROUPS), required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(check(a.group, a.out), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
