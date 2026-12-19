"""Frozen seed-17 correction repair. Do not mix normalizers or plan histories."""

from pathlib import Path
from . import head_panel as h
from .contract import CFG, RULES, check, content_hash, read
from .batches import save

SCHEMA = "v4r-morph-repair/1"
SOURCES = ("abc1", "legacy1")


def verify(bundle):
    h.verify_pair(bundle)
    initial, correction = bundle["head_pair"]
    check(
        bundle["sha256"] == h.REPAIR_ID
        and [m["sha256"] for m in bundle["head_pair"]] == [h.MODELS[name] for name in SOURCES],
        "wrong first or correction checkpoint",
    )
    for field in ("bounds", "phases", "delta", "certifier_q_margin", "seed", "drag_model"):
        check(initial[field] == correction[field], "incompatible " + field)
    check(content_hash(CFG) == RULES["config"], "configuration drift")
    return bundle


def package(folder, path):
    models = h.reference_models(folder)
    parts = [models["11"]["head_pair"][0], models["old1"]["head_pair"][1]]
    policy = verify(dict(head_pair=parts, sha256=h.pair_id(*(p["sha256"] for p in parts))))
    data = dict(
        schema=SCHEMA,
        student=policy,
        sources=list(SOURCES),
        config=RULES["config"],
        physics=RULES["physical"],
        morph=True,
        cycle_seconds=48,
        training=False,
    )
    save(Path(path), dict(data, sha256=content_hash(data)))
    return load(path)


def load(path):
    data = read(path)
    digest = data.pop("sha256")
    check(
        content_hash(data) == digest
        and data["schema"] == SCHEMA
        and data["sources"] == list(SOURCES)
        and data["morph"] is True
        and data["training"] is False
        and data["cycle_seconds"] == 48
        and data["config"] == RULES["config"]
        and data["physics"] == RULES["physical"],
        "invalid repair envelope",
    )
    return verify(data["student"])


def controller(env, checkpoint):
    """Load both authenticated heads; the second consumes the first retained plan."""
    check(env.morph is True, "morphing checkpoint cannot run on fixed arm")
    return h.DiagnosticStudent(env, load(checkpoint))
