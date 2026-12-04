# V4R earlier-window counterfactual policy iteration — 2026-12-04

Independent development revision of frozen f62f48e. Preserve all earlier
experiments, including their rejected stages and unfavorable independent results.
The completed PC-initialized run obtained 95/128 hits versus unchanged strong
PC 92/128. Its paired reward confidence interval crossed zero: NEEDS_REVISION.
The initializer's existing performance is not learned improvement.

## Hypothesis and frozen change

The training-only probe frozen before the previous final test found larger
measured opportunity at 576 s than 960/1152 s (25 to 29/32 available hits,
versus 25 to 26/32). These are measured best branches, not learned closed-loop
performance. The new hypothesis is that earlier interventions can use more
remaining flight time to coordinate range and terminal speed.

Retain exactly eight stages, processed backwards at
1152, 1056, 960, 864, 768, 672, 576, 480 s. Each stage can replace its frozen
parent for exactly one 48 s macro, then continues that same frozen parent on
the reached state. Deployment uses the same rule. Do not lengthen the macro
or interpolate an untrained policy between these clocks. Every clock is an
existing 48 s boundary. Earlier suffixes take more CPU time; unchanged label
counts do not imply unchanged wall time.

Everything else in PROTOCOL_PCINIT stays fixed: strong-PC initialization;
all 32 labeled macro actions including both original rules; five 16x16 networks;
seed 17; original rewards, normalization, grouped folds, margins, support guard,
full training/acceptance gates and stable-positive final criteria. No network
width, depth, reward or action tuning accompanies this clock experiment.
The unchanged PC and legacy fixed/morph methods remain independent controls.

## Scene isolation and interpretation

Keep the same training scene population and assignment procedure: per stage
64 whole scenarios, both targets, all 32 actions (4096 labels). This revision
does not increase the number of independently fitted scene groups. Fresh
acceptance seeds 31000..31127 and final seeds 32000..32063 are frozen before
execution. Prior opened tests 28000..28063 and 30000..30063 are development
history and must not be reused as independent evidence. Do not read or tune to
new final results until the policy has been frozen. Training folds alone fit
normalization, support bounds and networks; inner validation alone selects the
existing margin candidates.

Report every rejection, failure, missed target and seed. Do not add local
advantages across clocks to claim whole-flight improvement. Compare against
the unchanged PC on the SAME fresh final cases, not against its previous-run
hit count. Retain the original paired gate and scenario-cluster 95% reward
lower bound > 0 against both original rule and strong PC. Zero accepted stages
means NEEDS_REVISION and leaves final test unopened. One fit seed is a
development feasibility experiment, not a completed multi-seed study. Because
revisions are sequential development, a later selected version still needs a
separate predeclared confirmatory multi-seed experiment; do not pool or hide
unsuccessful revisions.

## Physics, execution, identity and budget

Full 2091-shape database, P2 certified dynamics and original integration,
1200 s mission, 8 s morph transition/lock, 3 s execution, 12 s low-level
feedback, 0.1 s independent audit, postcorrection, true OCP fallback, original
disturbances and +/-5 km, +/-25 m/s criteria are unchanged. The user-authorized
30 s lookahead remains OFF. Fixed RL training remains deferred. No modification
to physics, PC equations or the independent safety audit is authorized here.

Separate source commit, profile, frozen protocol and output identity are
mandatory; old artifacts cannot be silently reused under the new identity.
Run relevant engineering tests, actual OCP and complete continuation checks
before training. One allocation, 48 CPU/128 GB, 24 h hard cap, 18 h training
soft cap and at least 6 h final reserve; end or engineering failure releases
resources. Preserve scientific rejection labels without hidden retries.

Entry: python -m target_rl.v4r run --config
configs/v4r_pcinit_early_no_lookahead.yaml --out runs/v4r_early_20261204
--cpu-budget 48 --workers 48 --through report --max-wall-hours 24 --resume
