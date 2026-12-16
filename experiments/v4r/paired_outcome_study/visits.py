"""Verify the archived v9 training population, with no access to final-test cases."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .cohorts import Archive

MODEL_FILE_SHA = "ddcf3e6ea5e12639d44bee01dee61dd7f7871f1409d9430065553e9e65ac3766"
CHANGE = "ACCEPTED_IMPROVEMENT"
HOLD = "FEASIBLE_HOLD"
QUALIFIED = frozenset((CHANGE, HOLD))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      ensure_ascii=False).encode("utf-8")


def model_v9(root, a):
    blob = (Path(root) / "data/frozen_09.json.gz").read_bytes()
    check(sha(blob) == MODEL_FILE_SHA, "v9 archive mismatch")
    model = json.loads(gzip.decompress(blob))
    expected = next(v[-1] for v in a.meta["models"] if v[:2] == ["morph", 9])
    check(model["sha256"] == expected["sha256"] == sha(encode(
        {k: v for k, v in model.items() if k != "sha256"})), "wrong model identity")
    check(model["fit_identity"]["experiment"] == a.meta["experiment"] and model["seed"] == 17
          and len(model["fit_identity"]["plan_data"]) == 9, "wrong fitted experiment")
    return model


def original_round(root, i, expected, a):
    """Reconstruct a compact training-only receipt from the original indexed batch."""
    folder = Path(root) / "morph" / f"round_{i:02d}"
    raw_index = (folder / "index.json").read_bytes()
    check(sha(raw_index) == expected["index_sha256"], "unbound original index")
    ix = json.loads(raw_index)
    binding = json.loads((folder / "binding.json").read_bytes())
    check(binding["binding"] == ix["binding"] == expected["binding"] ==
          sha(encode({k: v for k, v in binding.items() if k != "binding"}))
          and binding["experiment"] == a.meta["experiment"]
          and binding["actor"] == expected["actor"] and binding["morph"] is True
          and binding["name"] == folder.name
          and binding["cases_sha256"] == a.meta["cohorts"]["train"][0], "invalid batch")
    rows = []
    for row in ix["records"]:
        key = row["case_id"]
        check(key in a.key, "unknown case")
        raw = (folder / "records" / (key + ".json.gz")).read_bytes()
        check(sha(raw) == row["record_sha256"], "record hash mismatch")
        record = json.loads(gzip.decompress(raw))
        data = record["data"]
        check(sha(encode(data)) == record["sha256"] and data["batch"] == ix["binding"]
              and data["row"]["case_id"] == key, "payload mismatch")
        values = []
        for j, (x, proposal, y, status, trace) in enumerate(data["labels"]):
            check(trace["status"] == status and trace["t"] == j * 48, "label trace mismatch")
            values.append([x, proposal, y, status, trace.get("stop_reason"), trace.get("prediction_reason")])
        rows.append([key, values])
    return dict(experiment=a.meta["experiment"], index_sha256=expected["index_sha256"],
                binding=ix["binding"], actor=binding["actor"], round=i, rows=rows)


@dataclass
class Panel:
    x: np.ndarray
    y: np.ndarray
    cases: np.ndarray
    scenarios: np.ndarray
    changed: np.ndarray


def verified_labels(labels, audit, delta, width):
    from target_rl.v4r.policy_control import LABEL_STATUSES, _executable_target

    check(len(labels) == audit[1] and len(labels) >= 2 and all(len(z) == 6 for z in labels),
          "incomplete visit")
    x, raw, target = [np.asarray([z[k] for z in labels], dtype=float) for k in range(3)]
    check(x.shape == (len(labels), width) and raw.shape == target.shape == (len(labels), len(delta))
          and all(np.isfinite(q).all() for q in (x, raw, target)), "bad label values or dimensions")
    status = [z[3] for z in labels]
    check(set(status) <= LABEL_STATUSES and status[0] == audit[3]
          and Counter(status[1:]) == Counter(audit[10]), "label status mismatch")
    keep = np.isin(status, list(QUALIFIED))
    check(int(keep[1:].sum()) == audit[2] and keep[0], "qualified count mismatch")
    check(np.array_equal(raw[0], target[0]), "altered initial target")
    for j in range(1, len(labels)):
        prev = x[j, -len(delta):]
        check(np.array_equal(_executable_target(prev, raw[j]), target[j]), "unvalidated correction")
        if keep[j]:
            check(np.array_equal(prev, target[j]) == (status[j] == HOLD),
                  "change/hold mismatch")
    scaled = (target[1:] - x[1:, -len(delta):] + delta) / (2 * delta)
    check((scaled >= -1e-12).all() and (scaled <= 1 + 1e-12).all(), "bad scaled target")
    return x, scaled, keep


def load_panels(a: Archive, model, source, *, original=False, audit_row=None):
    """Fold assignments come only from the bound model, never from group membership."""
    from target_rl.v4r.policy_control import DELTA
    source = Path(source)
    pinned = json.loads(Path(__file__).with_name("visit_hashes.json").read_text(encoding="utf8"))
    check(np.array_equal(model["delta"], DELTA), "normalization rule changed")
    mean = np.asarray(model["obs_mean"])
    std = np.asarray(model["obs_std"])
    scale = []
    blocks = {"fit": [], "holdout": []}
    all_visits = []
    missing = Counter()
    initial = Counter()
    for i, expected in enumerate(model["fit_identity"]["plan_data"]):
        check(i == expected["round"] and i <= 8, "look-ahead or missing round")
        if original:
            batch = original_round(source, i, expected, a)
            digest = sha(encode(batch))
        else:
            raw = gzip.decompress((source / f"data/visits_{i:02d}.json.gz").read_bytes())
            digest = sha(raw)
            batch = json.loads(raw)
        check(digest == pinned[str(i)], f"compact evidence hash mismatch in R{i}")
        check(batch["round"] == i and batch["experiment"] == a.meta["experiment"] and
              all(batch[k] == expected[k] for k in ("binding", "index_sha256", "actor")),
              "wrong collection identity")
        observed = set()
        for case, labels in batch["rows"]:
            check(case in a.key and case not in observed, "duplicate or unknown case")
            observed.add(case)
            x, y, keep = verified_labels(labels, a.lab[i][case], DELTA, len(mean))
            fold = a.fold[case]
            all_visits.append(f"r{i}_{case}")
            if fold == "fit":
                scale.append(x[keep])
            initial[fold] += 1
            if keep[1:].any():
                blocks[fold].append((case, x[1:][keep[1:]], y[keep[1:]],
                                     np.array([l[3] == CHANGE for l in labels[1:]])[keep[1:]]))
            else:
                missing[fold] += 1
            if audit_row is not None:
                for j, label in enumerate(labels):
                    audit_row(dict(case=case, scenario=a.key[case], fold=fold, collection=i,
                                   visit_index=j, first_eligible_version=i+1,
                                   role="correction" if j else "initial", status=label[3],
                                   stop_reason=label[4], prediction_reason=label[5],
                                   disposition=fold if keep[j] else "excluded",
                                   actor=expected["actor"], observation_sha=sha(encode(label[0])),
                                   raw_sha=sha(encode(label[1])), target_sha=sha(encode(label[2]))))
        check(observed == set(a.key), "missing case in round")
    # Historical fit_cases lists *both* partitions. Counts and the scaler bind
    # actual fit membership independently of that misleading field name.
    check(model["fit_cases"] == sorted(all_visits) and
          model["fit_counts"]["fitted_flights"] == initial["fit"] and
          model["fit_counts"]["holdout_flights"] == initial["holdout"] and
          set(model["holdout_scenarios"]) == {k[:-2] for k in a.key if a.fold[k] == "holdout"},
          "visit membership drift")
    X = np.concatenate(scale)
    check(np.allclose(mean, X.mean(axis=0), rtol=1e-11, atol=1e-11)
          and np.allclose(std, X.std(axis=0)+1e-8, rtol=1e-11, atol=1e-11), "scaler drift")
    result = {}
    for fold, parts in blocks.items():
        ids, obs, targets, changed = zip(*parts)
        ids = np.repeat(ids, list(map(len, obs)))
        panel = Panel((np.concatenate(obs)-mean)/std, np.concatenate(targets), ids,
                      np.asarray([a.key[k] for k in ids]), np.concatenate(changed))
        role = "train" if fold == "fit" else "holdout"
        check(len(ids) == model["label_training"][role+"_correction_labels"] and
              initial[fold] == model["label_training"][role+"_plan_labels"], "label count drift")
        result[fold] = panel
    check(set(result["fit"].scenarios).isdisjoint(result["holdout"].scenarios), "scenario overlap")
    return result["fit"], result["holdout"], dict(missing)
