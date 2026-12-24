"""Read-only bridge from the preselected g11 center student to the new curriculum.

The center run publishes one actor per generation. Only g0 and g1 student visits
are shared with the first center experiment (g0 has no student). Later training
data combine the original teacher trajectory and the sequential student rollout.
"""
from pathlib import Path

from . import contract as t, learn, sequential_design as sd, training_checkpoint as checkpoint
from .contract import c, check, digest, file_sha256, pc

# Independent copies from the locally verified job 39792102 return archive.
SEQ_ID = "cb0238829c45ac45ec280d9d9ffda02b55855b063ed14f7825c0086ef1b4c120"
MODEL = "1e7b3f42339b7374d5bfbcd4512501f877bd399b31ff56850e854d387ef743d4"
COMPLETE = "bed305b39a9fb2ab5da3b12c401d0e6644b27129dccb1c30f3c2d6249b56ad3c"


def _reader(root):
    def path(name):
        p = root / name
        check(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root),
              "invalid center source " + name)
        return p

    done = path("complete.json")
    check(file_sha256(done) == COMPLETE, "changed center completion receipt")
    receipt = c.read(done)
    check(receipt["experiment"] == SEQ_ID and receipt["job"] == "39792102"
          and receipt["flights"] == sd.BUDGET, "wrong center experiment")

    def read(name):
        p = path(name)
        check(file_sha256(p) == receipt["files"].get(name), "changed center file " + name)
        return c.read(p)
    return read


def _check_source(read, current):
    info = read("identity.json")
    check(SEQ_ID == info["id"] == digest({k: v for k, v in info.items() if k != "id"})
          and digest(info["source_training"]) == sd.RECORD
          and all(info[k] == current[k] for k in ("training_sha", "design", "panel_sha")),
          "center task or source drift")
    before, now = info["environment"], current["environment"]
    check(all(before[k] == now[k] for k in ("fit", "teacher_sha", "initial_grid", "design"))
          and all(before["runtime"][k] == now["runtime"][k]
                  for k in ("physics", "config", "teacher", "actor_source", "code")),
          "incompatible center execution contract")
    selected = read("selected.json")
    frozen = read("frozen.json")
    check(selected["experiment"] == SEQ_ID and selected["applied"] == MODEL
          and selected["accepted"][-1] == 11 and all(frozen[k] == v for k, v in selected.items())
          and frozen["models"]["champion"] == MODEL and frozen["teacher_sha"] == before["teacher_sha"],
          "wrong center selection")
    return selected


def _manifest(original, seqroot):
    read = _reader(seqroot)
    current, training, panels, _, bc, first, _ = sd.prepare(original)
    selected = _check_source(read, current)
    registry = set()
    # Reserve previous task coordinates and disturbance IDs, including unused
    # g12, the head diagnostic and evaluation. No evaluation outcome is read.
    for parts in training:
        for tasks in parts.values():
            t.claim(tasks, registry)
    for tasks in panels.values():
        t.claim(tasks, registry)

    models = [bc, first]
    accepted, chain, collectors = [], [], {}
    champion = sd.BC
    for g in range(1, 12):
        actor = models[g-1]
        decision = read(f"decisions/g{g:02d}.json")
        key = decision["candidate"]
        check(decision["generation"] == g and decision["collector"] == actor["sha256"]
              and decision["champion_before"] == champion, "wrong center collector or champion")
        collectors[str(g)] = actor["sha256"]
        if decision["gate"]["accepted"]:
            champion = key
            accepted.append(g)
        check(decision["champion_after"] == champion, "wrong center gate history")
        if g == 1:
            check(key == first["sha256"] == sd.FIRST, "changed common g1")
            continue

        tag = f"g{g:02d}_collect"
        points = training[g]["fit"] + training[g]["hold"]
        name = f"packets/{tag}/receipt.json"
        receipt = read(name)
        check(checkpoint._packet(seqroot, SEQ_ID, tag, {"student": actor["sha256"]}, points,
                                 c.teacher_model()["sha256"], True) == receipt,
              "changed center student packet")
        chain.append(file_sha256(seqroot / name))
        fit = read(f"fits/g{g:02d}.json")
        diag = fit["diagnostics"]
        model = pc.verify_policy(read("models/" + key + ".json"), cfg=c.CFG)
        meta = model["fit_identity"]
        check(fit["binding"] == digest(dict(experiment=SEQ_ID, generation=g, source=sd.RECORD,
                                           training=chain, parent=actor["sha256"], balanced=False))
              and fit["digest"] == digest(diag) and diag["collectors"] == collectors
              and key == model["sha256"] == diag["policy"] and meta == diag["identity"]
              and meta["parent"] == actor["sha256"] and meta["generation"] == g
              and meta["experiment"] == SEQ_ID and meta["learn_sha256"] == digest(learn.SPEC)
              and not meta.get("pooled_diagnostic") and len(meta["plan_data"]) == g+1
              and meta["plan_data"][:-1] == actor["fit_identity"]["plan_data"]
              and meta["scaler_sha256"] == bc["fit_identity"]["scaler_sha256"]
              and all(diag[h]["initialized_from"] == digest(actor[h+"_head"]) for h in learn.HEADS),
              "center fit or model chain changed")
        models.append(model)
    check(champion == MODEL == models[11]["sha256"] and accepted == selected["accepted"],
          "center g11 not selected")
    return models, training[:12], registry


def _visits(original, seqroot, models, training):
    history = []
    for g, parts in enumerate(training):
        points = parts["fit"] + parts["hold"]
        visits = sd.collection(original, parts, g, models[0])
        if g >= 2:
            check("student" not in visits, "stale student labels")
            visits.update(sd.archive(seqroot, f"g{g:02d}_collect", SEQ_ID, points,
                                     {"student": models[g-1]}, True))
        for i, p in enumerate(points):
            history.append(dict(p, teacher=visits["teacher"][i], student=visits["student"][i] if g else None))
    return history


def preflight(original: Path, seqroot: Path):
    """Check both training archives, all used packet hashes and actor lineage. No fitting."""
    models, _, _ = _manifest(original.resolve(strict=True), seqroot.resolve(strict=True))
    return models[11]


def load(original: Path, seqroot: Path):
    """Restore g0..g11 labels, checking their exact previous digest before any new flight."""
    original, seqroot = original.resolve(strict=True), seqroot.resolve(strict=True)
    models, training, registry = _manifest(original, seqroot)
    history = _visits(original, seqroot, models, training)
    # g10 was the collector that produced the g11 student visits.
    _, names, held, hashes, _, diag = learn._prepare(history, models[10], 11)
    chosen = models[11]
    check(hashes == chosen["fit_identity"]["plan_data"] and names == chosen["fit_cases"]
          and held == chosen["holdout_scenarios"] and len(history) == 2304
          and diag["collectors"] == {str(g): models[g-1]["sha256"] for g in range(1, 12)},
          "historical label or collector mismatch")
    return chosen, history, registry
