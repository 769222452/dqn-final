"""Freeze a dual pair only if the predeclared internal loss screen passes."""

import argparse
from pathlib import Path
import launch
from app import batches as b, contract as c, dual, head_panel as h
from fit_r0 import dataset


def build(archive, out):
    base = h.reference_models(launch.BASE / "evidence")["11"]["head_pair"][1]
    model, note = dual.combine(
        base, c.read(out / "policy_changed_x2.json"), dataset(archive, base), True
    )
    b.save(out / "dual_screen.json", note)
    if not note["passed"]:
        print("INTERNAL_SCREEN_REJECTED")
        return
    b.save(out / "policy_dual.json", model)
    print("FROZEN_CANDIDATE", model["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    build(a.archive, a.out)
