# V4R auxiliary hit-advantage experiment — 2026-12-04

This independent revision adds task-success information to counterfactual
advantage learning. Every complete action table supplies both the original
return difference and the recorded candidate-minus-parent hit indicator.
Five networks share their existing 16x16 hidden layers between two action-output
heads. Each head subtracts its own parent-action output. The two differential
MSE losses have equal weight. Whole-scenario bootstrap, normalization and OOB
checkpoint selection use fitting groups only.

The actor admits candidates with predicted mean hit difference at least zero,
then ranks them using the original return-advantage mean-minus-spread score.
The parent action has exact zero on both heads and remains the fallback.
This learned admission test estimates risk and carries no per-flight guarantee.
Inner grouped validation selects among the existing return margins only when
the selected actions have nonnegative measured net hit change. The outer
grouped gate requires the original positive return criterion and nonnegative
net hit change. The full training, acceptance and independent-test gates retain
their original definitions, including the no-hit-loss and safety conditions.

The inherited strong-PC initializer, all 32 actions, eight decision boundaries
1152, 1056, 960, 864, 768, 672, 576 and 480 seconds, 48-second macro continuation,
seed 17, per-stage 64 complete scenarios with two targets and all actions,
and five-member ensemble are retained. All previous outcome and rejection
records remain part of development history. Prior physical labels may be used
for explicitly identified offline development with their original identities
and parent policies. They cannot be silently relabeled as this run's evidence.

Acceptance scenarios are 33000..33127. Final scenarios are 34000..34063 and
remain unopened until the selector is frozen. Previous opened final scenarios
are development history. Report all rejected stages and unfavorable results.
The original final paired gate and scenario-cluster confidence interval must
support improvement against both the original rule and the strong PC.
A single fitting seed establishes feasibility only; publication confirmation
requires a separately frozen multi-seed study and fresh independent evaluation.

Target preparation permits at most 2,000,000 rejection draws per seed/stratum
in this profile. The initial engineering attempt exhausted the inherited
200,000-draw limit for seed 34042, stratum M, before any training or evaluation.
Metadata-only diagnosis found its first valid target at draw 211,207.
Continue the same seeded random stream and retain the first target satisfying
the original region, stratum and edge-margin conditions. Keep every seed and
both strata. This preparation extension preserves all previously found targets;
older experiment profiles retain their 200,000-draw cap. Target preparation
does not evaluate any policy or reveal future flight outcomes.

The full 2091-shape database, P2 dynamics and integration, 1200-second task,
8-second morph transition/lock, 3-second execution, 12-second feedback,
independent audit, postcorrection, true OCP fallback, disturbances, reward,
and +/-5 km and +/-25 m/s criteria are inherited unchanged. The authorized
30-second lookahead setting stays off. Fixed RL training remains deferred.
The original fixed/morph rule and strong-PC evaluation controls remain intact.

Use a distinct source commit, experiment identity and output directory.
The existing 48-CPU/128-GB allocation limit, 24-hour hard cap, 18-hour training
soft cap and six-hour final reserve apply. Release resources on completion or
engineering failure. Required validation covers dual-head gradient correctness,
parent subtraction, policy serialization and the actual certified execution
entry before training.

Entry: `python -m target_rl.v4r run --config configs/v4r_pcinit_hitguard_no_lookahead.yaml --out runs/v4r_hitguard_ready_20261204 --cpu-budget 48 --workers 48 --through report --max-wall-hours 24 --resume`
