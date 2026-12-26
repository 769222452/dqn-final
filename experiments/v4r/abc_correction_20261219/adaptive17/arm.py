"""Single immutable permission per process. The two arms have disjoint ledgers."""
import os
ARM = os.environ.get("ADAPTIVE17_ARM", "legacy")
if ARM not in ("legacy", "fixed", "morph"):
    raise ValueError("ADAPTIVE17_ARM must be fixed or morph")
FIXED = ARM == "fixed"
MORPH = not FIXED
PAIRED = ARM != "legacy"
def project(plan):
    if FIXED:
        plan = plan.copy()
        plan[3:] = 0.
    return plan
