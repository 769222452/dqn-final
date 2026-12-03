"""Install exact, pinned 2091 aero and controller assets for the isolated study.

The source repository is read only. Extra files live outside the historical
SHA256SUMS inventory and are separately checked before every study flight.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_COMMIT = "2b8139d2b9cf0fa195fbb71805d4024ae887a8d9"
FILES = {
    "data/geometry_f8d2000b/manifest.json": "e528f7ac6878a7c76b2dfd10b0b8597a499342d209009eaded7e9b967370e9aa",
    "data/geometry_f8d2000b/aerodynamics/p2_grid.npz": "3ba5c5bba7bd415d3cb0baae8f62cb047855cae4551e04644812102f6869a1aa",
    "data/surrogate_v4c/controller.json": "64558069a2a3b87f6fa8b2f133ed5837da26586f3619a9db374d12953b881fe3",
    "data/surrogate_v4c/controller.npz": "32c12209aae5e9a870227048fee30945c4e0ceccaffe4372921d61b9ccdb569b",
    "data/lookahead_v4c/AB_metrics.json": "0545c132eb286400d66f67d1a5da89e8cabb34bfbcd929d5064d5e92e8eef1a1",
    "data/lookahead_v4c/manifest.json": "25f50a325348542cb89ad5ea140dc106de82d08a9c8b91a3416c15ee3aba78a8",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_assets(root: Path = ROOT) -> dict:
    missing = []
    for name, expected in FILES.items():
        path = root / name
        if not path.is_file():
            missing.append(name)
        elif digest(path) != expected:
            raise ValueError(f"Asset hash mismatch: {name}")
    if missing:
        raise FileNotFoundError("Required assets absent: " + ", ".join(missing))
    snapshot = json.loads((root / "data/geometry_f8d2000b/manifest.json").read_text(encoding="utf-8"))
    if snapshot["status"] != "VERIFIED" or snapshot["geometry_count"] != 2091:
        raise ValueError("Unexpected 2091 snapshot identity")
    if "F8D_01351" not in snapshot["geometry_ids"] or len(set(snapshot["geometry_ids"])) != 2091:
        raise ValueError("Start shape or unique geometry IDs absent")
    model = json.loads((root / "data/surrogate_v4c/controller.json").read_text(encoding="utf-8"))
    if model["snapshot_sha256"] != FILES["data/geometry_f8d2000b/manifest.json"]:
        raise ValueError("Controller trained on a different snapshot")
    for label, name in (("mission_sha256", "configs/mission.yaml"),
                        ("trajectory_sha256", "configs/trajectory.yaml")):
        if model[label] != digest(root / name):
            raise ValueError(f"Controller {label} differs from historical maximum-range task")
    return {"reference_commit": SOURCE_COMMIT, "geometry_count": 2091,
            "start_geometry": "F8D_01351", "files": FILES, "model_control_contract": model["control_contract"],
            "qualification_scope": "Original qualification used a 96-candidate generator; full-2091 flights require a fresh flight-level check."}


def install(source: Path, root: Path = ROOT) -> dict:
    source = source.resolve()
    for name, expected in FILES.items():
        src, dst = source / name, root / name
        if not src.is_file() or digest(src) != expected:
            raise ValueError(f"Reference source missing or different: {name}")
        if dst.exists():
            if digest(dst) != expected:
                raise ValueError(f"Refusing to overwrite different asset: {name}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if digest(dst) != expected:
            dst.unlink()
            raise ValueError(f"Copy verification failed: {name}")
    return verify_assets(root)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, help="Reference checkout; omitted means verify installed assets")
    a = p.parse_args()
    result = install(a.source) if a.source else verify_assets()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
