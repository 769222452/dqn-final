"""The physical collection is sealed separately from its learning derivatives."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

from app import contract
from app.contract import CFG, Q, ROOT, RULES, read, teacher_model
from target_rl import config
from target_rl.plan_identity import (
    content_hash, dependency_manifest, file_sha256, runtime_versions, source_identity,
)
from target_rl.v4r import policy_control as pc

from . import cohorts
from .observables import FEATURE_NAMES
from .records import digest, encode, put, require, unpack

HERE = Path(__file__).resolve().parent
BASE = "bfe68b8858a528372fde606660c259b28c8bc891"
SOLVER = "dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd"
ACTORS = {"v12": "ecc0b09cabec170fe375df4f7146ea3e8063e6f7ea2b9bb490ef75473a0a1dce",
          "v1": "eb89a23698f605dd9bc16614364d30e76697a9bb89ac77c345d53f3ded6da7e0"}
TIMES = {"probe": [768], "cross": [576], "smoke": [384, 768], "full": [48, 192, 384, 576, 768, 960]}
EXPERIMENT = "896b5cdf1a8385907ad6594cf21847c381ae7ede54ad4590d842ce7d03654c0b"


def git(*args):
    return subprocess.check_output(["git", "-C", str(HERE), *args], text=True).strip()


def policies(folder):
    out = {}
    for name, version in (("v12", 12), ("v1", 1)):
        model = pc.verify_policy(read(folder / f"policy_v{version:02}.json"), cfg=CFG)
        require(model["sha256"] == ACTORS[name] and model["seed"] == 17
                and model["certifier_q_margin"] == Q == .05
                and model["fit_identity"]["experiment"] == EXPERIMENT
                and model["drag_model"]["sha256"] == teacher_model()["sha256"],
                "wrong historical actor " + name)
        out[name] = model
    return out


def design(profile):
    p = "smoke" if profile in ("probe","cross") else profile
    panels = cohorts.make(p)
    cohorts.validate(panels, p)
    if profile == "cross":
        # Each training fold reuses four targets across its own two L2 fields.
        # Both targets and environments are disjoint across folds. This is a
        # diagnostic stress test, not an estimate with the 50/30/20 weights.
        for role in ("fit","holdout"):
            src=panels[role]
            pts=[src[8], max((c for c in src if c["area"]=="F"),
                             key=lambda c:c["target"]["range_km"])]
            for band in ("B","C"):
                pts.append(next(c for c in src if c["area"]=="X" and c["b1_band"]==band))
            panels[role]=[dict(c,case_id=f"cross_{role}_{e['scenario']['seed']}_{j}",
                               scenario=e["scenario"],scenario_id=e["scenario_id"],slot=j)
                          for e in src[16::2] for j,c in enumerate(pts)]
        for role in ("dev","gate"):
            panels[role]=panels[role][-2:]
        return panels
    if profile == "probe":
        # Development diagnostics only. No result-dependent sampling.
        return {key: cases[:4 if key in ("fit", "holdout") else 2]
                for key, cases in panels.items()}
    return panels


def seal(folder, profile, source, *, check_only=None):
    if not __debug__:
        raise RuntimeError("disabled validation")
    folder = folder.resolve()
    work = Path(git("rev-parse", "--show-toplevel")).resolve()
    require(not any(folder.is_relative_to(p) for p in [work, ROOT.resolve()]) and
            (check_only or not folder.is_relative_to(source.resolve())),
            "choose a separate evidence directory")
    require(Path(contract.__file__).resolve().parent.parent ==
            HERE.parents[1] / "abc_correction_20261219", "unexpected driver import")
    status=git("status","--porcelain","--","../../abc_correction_20261219")
    require(not status and not git("diff","--name-only",BASE,"--","../../abc_correction_20261219"),
            "baseline driver differs")
    require(Path(os.environ["LABEL_SRC"]).resolve() == ROOT.resolve(), "wrong solver import")
    solver = source_identity(ROOT)
    require(solver["commit"] == SOLVER and solver["source_clean"]
            and not subprocess.check_output(["git","-C",str(ROOT),"status","--porcelain",
                                             "--","experiments/v4r/paired_admission_20261216"]),
            "solver is not the pinned clean tree")
    deps = dependency_manifest(CFG, ROOT, active_only=True)
    require(content_hash(CFG) == RULES["config"] == content_hash(config.load())
            and deps["sha256"] == RULES["physical"] and deps["candidate_count"] == 2091
            and deps["candidate_mode"] == "all" and CFG["chain"]["true_ocp_fallback"]
            and not deps["runtime"]["safety_options"]["lookahead_enabled"]
            and CFG["hit"] == {"range_km": 5., "speed_mps": 25.}
            and CFG["mission"]["duration_s"] == 1200
            and os.environ.get("CERTIFIED_FLIGHT_REQUIRE_COMPILED")=="1", "physics drift")
    panels = design(profile)
    actors = policies(source)
    paths = [HERE / (name+".py") for name in
             ("__init__", "cohorts", "observables", "records", "trajectory", "identity", "runner")]
    files = {p.name:file_sha256(p) for p in paths}
    prior = git("log", "-1", "--format=%H", "--", *map(str,paths))
    dirty = git("status", "--porcelain", "--", *map(str,paths))
    require(profile!="full" or (prior and not dirty), "commit the collection code first")
    spec = dict(protocol="paired-returns/1", profile=profile, times=TIMES[profile],
                seed=17, reserved_test=False, rollout="one 12s delta_CL then frozen v12",
                morph="v12 request, active transitions unchanged", reference=ACTORS,
                features=FEATURE_NAMES, solver=solver, driver=BASE, source=files,
                collection_commit=prior, collection_changes=dirty, physics=deps,
                config=CFG, cases=panels, runtime=runtime_versions(),
                policy_bytes={k:digest(v) for k,v in actors.items()})
    signature = digest(spec)
    if check_only is not None:
        require(signature==check_only, "live solver, config, collection or runtime drift")
        return spec,signature
    marker = folder / "study.json"
    if not marker.exists():
        require(not folder.exists() or not any(folder.iterdir()), "nonempty unbound directory")
    put(marker, encode(dict(identity=signature, spec=spec)))
    for name, policy in actors.items():
        put(folder / ("policy_v12.json" if name=="v12" else "policy_v01.json"),encode(policy))
    return spec,signature


def open_study(folder, identity, *, live=False):
    doc = unpack((folder/"study.json").read_bytes())
    require(identity == doc["identity"] == digest(doc["spec"]), "study changed")
    for name, signature in doc["spec"]["source"].items():
        require(file_sha256(HERE/name) == signature, "worker collection source differs")
    spec=doc["spec"]
    require(encode(runtime_versions())==encode(spec["runtime"]) and
            os.environ.get("CERTIFIED_FLIGHT_REQUIRE_COMPILED")=="1" and
            content_hash(config.load())==content_hash(spec["config"]) and
            Path(os.environ["LABEL_SRC"]).resolve()==ROOT.resolve(), "live environment differs")
    if live:
        seal(folder,spec["profile"],folder,check_only=identity)
    return spec
