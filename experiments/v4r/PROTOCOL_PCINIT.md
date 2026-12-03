# V4R PC-initialized counterfactual policy iteration — 2026-12-04

This independent development revision starts from the unchanged strong
predictor-corrector, then learns genuine certified counterfactual improvements.
It does not replace RL by PC and cannot count the initializer's existing success
as a learning gain. Strong PC remains an unchanged separately evaluated control.
The previous `51ec60b` result (29/128 vs strong PC 108/128) is preserved. Its
opened test 28000..28063 is development evidence only, never a new test.

## Frozen invariants and scientific changes

All physical/task/reward/safety rules of PROTOCOL_TRUST and the user-authorized
no-lookahead runtime remain. In particular: 2091 shapes, true certified P2
physics and original integration, 1200 s, 8 s transition/lock, 3 s execution,
12 s low-level feedback, 0.1 s independent audit, postcorrection, true OCP
fallback, original disturbances and hit tolerances +/-5 km and +/-25 m/s.
Fixed-geometry RL stays deferred. No changes to JointController, its PC solver,
legacy initial rule, classical comparison, or physical source files.

The 30 original `(r,w)` options and original LEGACY_RULE keep IDs 0..30. Add
STRONG_PC as ID31 for morph permission only; it runs the existing Q12 three-phase
PC at its existing 48 s cycle and preserves its complete warm-start state.
The initial morph policy always selects ID31. Every sampled state includes all
32 labels, including the parent zero-advantage check and LEGACY_RULE. No action
without labels can be chosen. Fixed classical dictionaries remain unchanged.

The controller's complete logical state is stored as hash-checked JSON inside
the flight snapshot, including current plan, legacy plan, cycle, counters and
configuration. Reconstruct the predictor's bound method on restoration. During
a non-PC macro, the PC state is retained; when control returns, its original
cycle condition replans from the actual reached state. An unknown state field
is an engineering error, not silently discarded. Same input/reference full
flight and JSON restore must match exact terminal values and actions. Modified
macro then frozen nonempty parent must match full candidate deployment.

Keep the eight previously specified single times 1152..816 in steps of 48 s,
five 16x16 MLP members, fit seed17, original learning/reward/threshold/gates,
fit-only support and nested whole-scenario folds. Training scenarios unchanged;
new acceptance 29000..29127, independent test 30000..30063, both F/M targets.
Both online features and nominal planning remain restricted to measured/current
estimated information; no true future disturbance or future measured endpoint.

## First cloud run: bounded training-only opportunity diagnostic

Run engineering checks first. Choose 16 whole training scenarios using the
fixed RNG seed20261204 permutation of sorted training scenario IDs, both F/M
targets. At each of 576,960,1152 s save the same complete PC-parent state and
generate all32 branches: 96 planned states, 3072 planned labels. Missing states,
generation/physical/numerical/other failures are retained and classified. Use
the original failure handling, identity, attempt store and integrity checks.
No fitting, acceptance evaluation, or independent test is run in this first
bounded diagnostic allocation. Review its output before a later full run.
Report distributions and individually measured best-case opportunity; never
sum advantages at different clocks as a complete policy return.

## Subsequent learning and success gate

Proceed only after reviewing complete diagnostic evidence. Each learned stage
replaces its parent at one time, then resumes the frozen parent on the reached
state. Original full training and acceptance safety/hit/reward gates remain.
Independent final success requires positive original paired gates and positive
scenario-cluster95% reward lower bound against BOTH original rule and unchanged
strong PC. Retaining the initial PC (zero accepted stages) is NEEDS_REVISION
and leaves final test unopened. One fit seed remains feasibility evidence only.

Use independent output/source identity and preserve all prior artifacts. One
48CPU/128GB allocation at a time, at most24h, training soft18h and at least6h
final reserve. End or engineering exception releases resources, no automatic
scientific reruns. Diagnostic may use a shorter allocation; all failures and
negative outcomes remain evidence.
