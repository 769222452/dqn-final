"""Import a completed training stage without using its downstream evaluation."""
import re
from . import contract as t, flights, report, space
from .contract import check, c, digest, file_sha256


def _packet(path, uid, tag, models, points, teacher, collect):
    folder = path/"packets"/tag
    meta = dict(schema="adaptive17/jobs1", experiment=uid, tag=tag, models=models,
                collect=collect, teacher=teacher, points=points)
    key = digest(meta)
    check(c.read(folder/"jobs.json") == dict(meta, key=key), "training job changed")
    receipt = c.read(folder/"receipt.json")
    n = len(models)*len(points)
    check(receipt["key"] == key and receipt["n"] == n and
          len(receipt["blocks"]) == n//48 and flights.manifest(folder) == receipt["blocks"],
          "training packet incomplete or changed")
    return receipt


def training_record(path, uid, pin):
    """Read only the 26 training batches and the model frozen before evaluation."""
    check(space.CENTER_ONLY and not (path/"complete.json").exists(), "expected training-only source")
    check(re.fullmatch("[0-9a-f]{64}", pin) and file_sha256(path/"frozen.json") == pin,
          "wrong frozen training checkpoint")
    files = {}
    def read(name):
        p = path/name
        check(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(path.resolve()),
              "invalid training source")
        files[name] = file_sha256(p)
        return c.read(p)

    info, frozen = read("identity.json"), read("frozen.json")
    hist = read("history.json")
    read("dagger_frozen.json")
    check(info["id"] == uid == frozen["key"] and files["frozen.json"] == pin and
          info["teacher_sha"] == frozen["teacher_sha"] and info["design"]["schema"] == "adaptive17/center/1",
          "different training experiment")
    report.check_history(path, uid, hist, frozen)
    training, total = [], 0
    for g, h in enumerate(hist):
        tag = f"g{g:02d}"
        check(read(f"decisions/{tag}.json") == h, "decision changed")
        points = [read(f"targets/{g:02d}_{s}.json") for s in ("fit", "hold", "admit")]
        check(list(map(len, points)) == [160,32,192] and digest(points[2]) == h["admission_set"],
              "wrong center training panels")
        parent = h["parent"]
        a, b = {"teacher": None}, {"candidate": h["candidate"]}
        if g:
            a["student"] = b["parent"] = parent
        for split, actors, tasks in (("collect", a, points[0]+points[1]), ("admit", b, points[2])):
            key = tag+"_"+split
            r = _packet(path, uid, key, actors, tasks, info["teacher_sha"], split == "collect")
            rel = "packets/"+key+"/receipt.json"
            check(read(rel) == r, "training receipt changed during validation")
            total += r["n"]
            if split == "collect":
                training.append(files[rel])
        fit = read(f"fits/{tag}.json")
        check(fit["binding"] == digest(dict(experiment=uid, training=training, generation=g, parent=parent))
              and fit["digest"] == digest(fit["diagnostics"])
              and fit["diagnostics"]["policy"] == h["candidate"], "fit history changed")
        sha = h["candidate"]
        check(re.fullmatch("[0-9a-f]{64}", sha), "invalid training model name")
        p = read("models/"+sha+".json")
        check(p["sha256"] == sha == digest({k:v for k,v in p.items() if k!="sha256"}),
              "changed training candidate")
    check(total == 9600 == sum(h["flights"] for h in hist), "incomplete training")
    return dict(schema="adaptive17/training-only/1", experiment=uid, frozen_sha=pin,
                training_flights=total, independent_evaluation="NOT_IMPORTED", files=files)
