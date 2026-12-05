# Decision-aligned counterfactual API revision, 2026-12-05

This independent development revision is explicitly authorized after the frozen
five-round terminal-guard diagnosis. Existing protocols, checkpoints, labels,
negative results and physical source files remain unchanged. No learning success
is assumed. The five previously examined outer folds are now development data.

## Frozen changes before first revised fit

Retain five 16-by-16 action-conditioned networks, all 32 measured actions,
48-second feedback macros, frozen-parent continuation, 38 observable features,
and the eight original backward decision clocks. Original G, hit tolerances,
full-flight acceptance criteria and physical constraints do not change.

1. Terminal heads remain auxiliary supervision only. They do not impose an
   additional maximum-error objective or freeze a predicted-successful parent.
   H remains supervised; actual grouped hit outcomes calibrate the selector.
2. Every label has positive fitting weight. Within each state, half of action
   mass is uniform; half is shared equally among nonempty outcome classes:
   rescued hit, lost hit, other positive G, other negative G, zero G.
   Existing bootstrap-only parent-hit/miss state balancing remains. Labels and
   all reported unweighted task scores are unchanged.
3. Add a squared pairwise ordering loss of weight 0.25 to the original weighted
   G/H/terminal losses. Compare each action against the mean prediction of all
   tied true-best actions, with margin equal to its measured G regret. No model
   prediction is converted into a physical label.
4. Train each member for 3000 Adam steps, inspect every 100 steps. Prefer the
   checkpoint with greatest actual scenario-mean OOB selected advantage among
   checkpoints with positive gain and nonnegative net hit change. Single-member
   checkpoint selection uses G prediction and margin 0.03. If none qualifies,
   use minimum OOB fitting loss. OOB consists of complete excluded scenarios.
5. Use the unchanged 82/20/26 scenario split for each clock. Only the inner 20
   groups calibrate beta in [0,0.5,1] and margin in [0,0.01,0.03]. Choose greatest
   actual scenario-mean advantage with nonnegative net hit change. Tie breaks:
   greater net hits, then larger beta, then larger margin. No admissible setting
   means an explicit parent fallback. No automatic refit on outer groups.
6. Replace coordinatewise data bounds by nearest standardized RMS distance.
   Fit normalization and references on fitting groups only. Radius is the 95th
   percentile (higher order statistic) of nearest leave-one-scenario-out fitting
   distances. New values of constant fitting features, nonfinite values, and
   wrong decision clocks fail support. This is empirical coverage, not a safety
   or calibrated confidence guarantee. Physical certification remains separate.
7. The original grouped outer and complete certified training/acceptance gates
   remain. Ensemble standard deviation is a tunable heuristic, not a confidence
   interval. All nine calibration outcomes and all checkpoint metrics are saved.

## Reuse and independent evidence

First reuse only the fully verified 40,960 labels from source
`ab3e9728e3cc15e7a0be44e7e160badf13135099`, identity
`ca0f732f523be908d47671d9d5189fb1f88a2010efd702d1199eea2815996431`.
The gzip SHA-256 is
`5a088b2a4942d317ec0d6e22a5ebed571e01fdc9ca7c2e068d38a0b05e9e09fb`.
Verify complete 32-action tables, original consumed hashes, source parent,
physical/control configurations, and actual outcome differences. Preserve
original identity as provenance; never relabel old results as new flights.

No acceptance/test data tune this revision. Acceptance 35000..35127 and final
test 34000..34063 remain unopened during replay. Old outer folds are development
diagnostics, not independent validation after their earlier use in diagnosis.
One policy seed 17 with five ensemble members remains a single policy-seed study.
Do not add single-clock oracle gains or infer a combined multi-stage gain.

Before cloud allocation: numerical-gradient, class-weight, grouped leakage,
checkpoint selection, endpoint-veto regression, support, frozen save/reload,
identity checks, and existing relevant tests. Then run the revised fitting on
the fixed existing data. New certified flights are conditional on useful
development evidence and a writable storage plan with inode headroom. Preserve
all cloud raw evidence; do not delete old files to bypass the full file quota.

All 2091 geometries, P2, 1200 s task, 8 s transitions/locking, 3 s certified
execution, true OCP fallback, disturbances, limits and 5 km / 25 m/s success
criteria stay unchanged. User-authorized 30 s lookahead remains OFF. Fixed RL
training remains deferred. No large new cloud label batch is needed for replay.
