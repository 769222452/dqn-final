"""Bind every comparison to a frozen runtime, teacher, code and study design."""

from __future__ import annotations

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

from target_rl import config
from target_rl.plan_identity import (
    _git,
    content_hash,
    dependency_manifest,
    file_sha256,
    runtime_versions,
    source_identity,
)
from target_rl.v4r import drag_residual
from target_rl.v4r import paired_evidence as audit
from target_rl.v4r.contracts import validate

HERE = config.ROOT / "experiments/v4r/paired_admission_20261216"
ROOT = config.ROOT
LEGACY = HERE.parent / "full_dagger_convergence_20261210"
CONFIG = "configs/v4r_decision_restart_s23.yaml"
CFG = config.load(ROOT / CONFIG)
LOCK = "F8D_01351"
NET, LABEL = "student", "relabel"
SEEDS = (17, 23, 41, 59, 83)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return audit.strict_json(Path(path).read_text(encoding="utf-8"))


def encode(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


# Keep the historical declaration intact. Every new identity binds both files.
BASE_RULES = read(HERE / "protocol.json")
EXTRA = read(HERE / "extensions.json")
check(BASE_RULES["variants"].keys().isdisjoint(EXTRA["variants"]), "cannot override a baseline")
RULES = dict(BASE_RULES, **EXTRA)
RULES["variants"] = {**BASE_RULES["variants"], **EXTRA["variants"]}
RULES["variants"]["balanced"] = dict(
    guard=True, refresh=False, unique_first=True, collect_latest=True
)
P = read(LEGACY / "protocol.json")
REV = read(LEGACY / "review_v2.json")
P["convergence"].update(REV["convergence"])
Q = P["certifier_q_margin"]


@lru_cache(None)
def teacher_model():
    path = ROOT / P["teacher_model"]
    check(file_sha256(path) == RULES["teacher_file"], "teacher file mismatch")
    model = read(path)
    drag_residual.verify_model(model)
    return model


def runtime():
    from target_rl.chain import core

    env = core(False)["env"]
    check(
        env.db.ids[env.start] == LOCK
        and env.oracle_enabled
        and env.lookahead_guard is None
        and len(set(env.db.candidates)) == 2091,
        "chain runtime mismatch",
    )
    return env


def check_sampling(seed, variant, manifest):
    from .cohorts import NAME, input_identity

    if variant == "balanced":
        from .balanced import NAME
        from . import l2_panels
        if manifest["name"] == "L2-core-readiness-v1":
            NAME = manifest["name"]
            check(manifest["plan"]["roles"] == ["grow"] and manifest["plan"]["profile"] == "core_readiness"
                  and manifest["plan"]["held_scenes"] == 20 and manifest["rounds"] == 2,
                  "invalid core design")
        if manifest["name"] == "L2-DAgger-area-v1":
            NAME = manifest["name"]
            check(manifest["plan"]["roles"] == ["grow", "wide"] and manifest["plan"]["profile"] == "curriculum_pilot"
                  and manifest["plan"]["held_scenes"] == 20 and manifest["rounds"] == 3,
                  "invalid pilot design")
        if manifest["name"]==l2_panels.NAME:
            NAME=l2_panels.NAME
            check(manifest["plan"]["roles"]==["fixed","morph"] and
                  manifest["plan"]["seal"]==l2_panels.SEAL and manifest["plan"]["gates"]==l2_panels.GATES,
                  "unbound L2 sources")

    check(
        seed == 17
        and variant in ("anchored", "fresh", "guarded", "balanced")
        and manifest["variant"] == variant
        and manifest["fit_seed"] == seed,
        "wrong seed or scheduling choice",
    )
    check(
        manifest["name"] == NAME and manifest["binding"] == input_identity(),
        "changed experiment adapter or inputs",
    )


def identity(seed, variant, workers, manifest, correction_mode="uniform"):
    from .dual import RULE

    check(correction_mode in ("uniform", "dual"), "unsupported correction mode")
    check_sampling(seed, variant, manifest)
    validate(CFG)
    check(
        manifest["fit_seed"] == seed
        and manifest["rounds"]
        == (
            2 if variant == "balanced" and manifest["name"]=="L2-core-readiness-v1" else 3
            if variant == "balanced" and (manifest["plan"]["profile"] == "smoke" or manifest["name"] == "L2-DAgger-area-v1")
            else P["maximum_generations"]
        )
        and manifest["test_access"] is False,
        "unbound seed, budget or split",
    )
    check(
        seed in SEEDS and variant in RULES["variants"] and 1 <= workers <= (96 if manifest['name'] in ('L2-DAgger-area-v1','L2-core-readiness-v1') else 44),
        "unregistered experiment options",
    )
    check(content_hash(config.load()) == content_hash(CFG) == RULES["config"], "config mismatch")
    check(
        Q == 0.05 and P["maximum_generations"] == 30 and P["minimum_generations"] == 8,
        "legacy budget mismatch",
    )
    deps = dependency_manifest(CFG, ROOT, active_only=True)
    check(
        deps["sha256"] == RULES["physical"]
        and deps["candidate_count"] == 2091
        and deps["candidate_mode"] == "all"
        and CFG["chain"]["true_ocp_fallback"]
        and not deps["runtime"]["safety_options"]["lookahead_enabled"],
        "dependencies changed",
    )
    source = source_identity(ROOT)
    study_status = _git(
        ROOT,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "--",
        str(HERE.relative_to(ROOT)),
        str(LEGACY.relative_to(ROOT)),
    )
    source["study_status"] = study_status.splitlines()
    source["source_clean"] &= not bool(study_status)
    code = {
        p.relative_to(ROOT).as_posix(): file_sha256(p)
        for folder in (HERE, LEGACY)
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix in (".py", ".json")
    }
    check(
        content_hash({p.name: file_sha256(p) for p in LEGACY.glob("*.py")}) == RULES["base_driver"],
        "legacy protocol code mismatch",
    )
    check(
        content_hash([read(LEGACY / x) for x in ("protocol.json", "review_v2.json")])
        == RULES["protocol_digest"],
        "legacy protocol changed",
    )
    check(source["commit"] == manifest["plan"]["source"], "upstream source revision changed")
    rt = runtime_versions()
    rt["execution_environment"]["CF_RUNTIME"] = CFG["chain"]["runtime"]
    obj = dict(
        schema="v4r-balanced-dagger/1" if variant == "balanced" else "v4r-abc-correction/2",
        correction_mode=correction_mode,
        correction_rule=RULE if correction_mode == "dual" else None,
        source=source,
        code=code,
        runtime=rt,
        config=CFG,
        python=file_sha256(sys.executable),
        physics=deps,
        teacher=teacher_model()["sha256"],
        seed=seed,
        variant=variant,
        design=manifest,
        workers=workers,
        limits=P["convergence"],
        rules=RULES,
        test_access=False,
    )
    return dict(obj, id=content_hash(obj))
