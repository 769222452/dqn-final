"""Fixed design. Select corrections by time and training eligibility only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PANEL = "c5a0f82c87613287157d987dd1256a749c55d982801d9410d499be50bbf2003f"
PANEL_FILE = "023584c369e7496200fc3c9f85f6edf88b7733a2844b68f68a7d870560458264"
POLICY = "04eda3e691450d5b916046251facc80e96668683832396649529cf3e79e666b6"
POLICY_FILE = "6293399c5b0e73b9759a1cded45031cf2c3d48ea0833d5ac1271a0850b90c0c9"
INDEX = "7b14ed8aa2ac5c81188f918e08437ca021f93fc51ce2344bdd8625378989c75e"
BINDING = "3cdfc79ef2dffb5c0165e175ef8f21e719367b34946f4eb9db3bd2058aab6a68"
TRAIN = "4d8ba028b2c887bebbfbb9e154c1f191b8508e9db7729e786b9040496dc91407"
CONFIG = "11002db389fe4dcf5264422d9b05ea0d5a6ade82ff22c6dafe88760b80d8d4f7"
QUALIFIED = ("ACCEPTED_IMPROVEMENT", "FEASIBLE_HOLD")
ROLES = ("initial_student", "initial_teacher", "correction_student",
         "correction_teacher", "correction_keep")
DESIGN = dict(schema="teacher-pair32/1", panel=PANEL, policy=POLICY, batch=BINDING,
              config=CONFIG, index=INDEX, train=TRAIN, test_access=False,
              intervention="one_current_validated_training_target_then_frozen_v9",
              correction="first_qualified_change_after_initial_or_missing",
              anchor="previous_plan_once", source="archived_training_R9", seed=17,
              same_student_plant=True, no_outcome_selection=True, no_promotion=True)


def check(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def read(path, digest=None):
    data = Path(path).read_bytes()
    if digest is not None:
        check(sha(data) == digest, f"hash mismatch {path}")
    return json.loads(data)


def correction_index(labels):
    check(labels and labels[0][3] in QUALIFIED, "missing initial plan")
    return next((j for j, label in enumerate(labels)
                 if j > 0 and label[3] == QUALIFIED[0]), None)


def task_names(index):
    return ROLES if index is not None else ROLES[:2]


def compare_baseline(result, reference, j):
    """Check the realized parent suffix against the historical student record."""
    outcome = reference["row"]
    differences = [key for key in ("hit", "reason", "failure_category", "G", "t_end",
                                    "range_km", "V_end", "min_margin", "n_switches",
                                    "dD_km", "dV_mps", "h_end")
                   if result["row"][key] != outcome[key]]
    for name, offset in (("requests", j*4), ("execution", j*16), ("plans", j)):
        if result[name] != reference[name][offset:]:
            differences.append(name)
    return differences
