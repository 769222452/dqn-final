# Whole-policy restart from strong PC, seed 23, 2026-12-05

The user explicitly selected a whole-policy restart from strong PC, retaining
all previous results as controls. This run has its own source branch, identity
and output directory. It imports no learned weights or accepted stages.

Before fitting, freeze one policy-fitting seed, 23. Round fitting seeds are
2300 through 2307; each still fits five ensemble members. This is one additional
policy seed, not five policy seeds. The only resolved configuration differences
from the decision profile at 86a262875f602763788d4ccab1fde01edf52abdc are the
experiment tag, profile name and training seed. No loss, reward, action,
normalization, calibration, physics or acceptance threshold changes.

Use the unchanged backward clocks 1152, 1056, 960, 864, 768, 672, 576, 480 s.
At each clock, all 128 training disturbance groups and both targets supply up
to 256 complete 32-action tables. Every branch executes the 48 s macro then
continues with that round's frozen accepted parent. Maximum: 65,536 labels.
Unreachable states and all negative/failed results remain in the evidence.
Use the existing train_rounds implementation. A rejected scientific candidate
counts as a completed round and keeps its parent; continue to the next clock.
Do not refit failed clocks or add seeds in response to validation outcomes.

All existing grouped and full-flight gates remain. Full training mean gain
must be positive; full acceptance mean gain must exceed 0.005. Net hits must
not fall, and physical violations and total failures must not increase.
This is not an individual-case nondegradation guarantee. Seed 23 changes
bootstrap and grouped splits. All these training-group holdouts are development
evidence after prior analyses; none is a fresh independent test. Acceptance is
used only by the existing adoption gate. Do not open the final test split.

Keep all 2091 geometries, P2, the 1200 s mission, 8 s transition and locking,
3 s certified execution, true OCP fallback, disturbances and constraints. The
user-authorized 30 s lookahead remains OFF. Fixed-geometry RL stays deferred.

Allocate one 48 CPU / 128 GiB Slurm job. Twelve-hour hard cap; stop dispatch at
11.5 h, drain safely, and release on completion or engineering failure without
requeue. Estimated allocation 6-10 h is a planning estimate, not a guarantee;
hard allocation ceiling is 576 core-hours. Set a 140 GB new-output guard and
stop dispatch before account inode exhaustion. Never delete old evidence to
make space. Operational guards and their actual settings belong in the run
identity. Preserve completed rounds and partial raw evidence on interruption.

Before dispatch: verify source/dependency identities, inherited physical
contract, targeted regression tests, a real certified strong-PC flight, and
serial/48-worker calibration. Existing source and dependency receipts may be
reused only for unchanged files and must remain explicitly attributed.

After training, freeze the complete accepted policy and compare its full
training/acceptance flights with the strong-PC initializer. Preserve the old
seed-17 policy and paired results as historical controls, clearly attributed;
do not overwrite them or silently reuse their labels under a new identity.
Report all eight rounds, accepted and rejected stages, hits gained and lost,
negative-return cases, failures, elapsed wall time and allocated core-hours.
