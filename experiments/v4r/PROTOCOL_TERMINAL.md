# Terminal-margin supervised counterfactual API (2026-12-04)

This is a new, separately identified development experiment. The user authorized
method revision and automatic cloud execution after inspecting the stopped
hitguard batch. Historical source, labels, rejected policies and flights remain
immutable. No original hit or reward criterion changes.

## Frozen changes

- Retain five 16-by-16 networks, all 32 options, a 48 s intervention followed by
  the frozen parent, and backward clocks 1152,1056,960,864,768,672,576,480 s.
- Keep original certified return advantage G and hit difference H targets.
  Add two continuous auxiliary heads for `asinh(dD_km/5)` and
  `asinh(dV_mps/25)`, using actual terminal outcomes for every candidate,
  including failures. G/H MSE heads have weight 1, each auxiliary head .1;
  G/H are differential
  about the parent action; terminal heads are absolute, signed errors.
- A shared action-conditioned network consumes the state and a seven-value
  descriptor (normalized r,w,r-squared,w-squared,numeric,legacy,PC flags).
  All 32 options remain individually evaluated on the certified chain. Descriptor
  sharing does not interpolate or invent labels. Five networks each have two
  hidden layers of 16, four scalar heads; no independent per-option trunk.
- Within each bootstrap fitting sample, weight parent-hit and parent-miss states
  to equal total fitting mass. The two weights are computed only from that
  sample, then reused for its OOB loss. All examples remain, no oversampling of
  a selected good action, no label changes. If only one class occurs, use uniform
  weights. Full-flight metrics and gates retain original unweighted cases.
- Append eight online-observable features: the PC controller's current six
  plan parameters, validity flag, and remaining time to its next replanning
  cycle. At initialization with no stored PC plan, expose the existing default
  plan and validity=0. No future disturbances or outcomes enter actor features.
- Continue scenario-grouped bootstrap, OOB checkpoint selection, disjoint inner
  margin tuning and outer validation. No acceptance or test data tune the model.
- Keep return score `mean_G-std_G`; require `mean_H-std_H>=0`. For each member,
  compute the parent's maximum absolute transformed error minus the candidate's;
  require the mean of this paired risk improvement minus one ensemble standard
  deviation to be positive. Preserve the parent if its upper endpoint estimate is already inside
  `asinh(1)` on both axes. These are heuristic uncertainty filters, not formal
  confidence intervals or safety guarantees. The parent remains always legal.
- Original margins [0,.01,.03], original full-flight acceptance gates and
  unchanged original success tolerances apply. No softening of evidence gates.

## Splits and execution

Train 22000..22127, all 128 scenario groups and both target strata per stage.
Thus 256 states and 8192 complete action outcomes per completed stage, with
7936 alternatives plus 256 baseline-action checks. Previous 64-group stages
showed fitting/nonfitting transfer failure; the new profile no longer uses an
unlabelled half of the training scenarios at each stage. Holdouts still split
whole scenarios; extra states are not independent disturbances.
Fresh acceptance 35000..35127. The still-unopened final test 34000..34063 is
retained and evaluated only after policy freezing. Older 33000 acceptance data
are development evidence and never fed to fitting, margin selection or acceptance.
One policy seed 17 and five ensemble members: this is not a five-seed study.

All 2091 geometries, certified physical integration, original disturbance,
8 s transition/locking, 3 s execution, true OCP fallback, limits, reward, mission
and success criteria remain unchanged. The 30 s lookahead remains OFF under
the user's explicit instruction. No fixed-geometry RL training is added.

Before the batch: numerical-gradient, frozen-schema, save/load, current-state
feature, parent-preservation checks, existing regression suite, and actual
certified parent/counterfactual continuation checks. Failure does not qualify as
a successful experiment. Preserve every label and rejected stage.

Use a distinct source commit and output directory. 48 CPUs, 128 GB, hard 24 h,
18 h training budget, 6 h final reserve. No automatic requeue. Exit releases the
allocation. Do not modify the other conversation's running allocation.

The budget estimator derives its state count from the actual workload (256),
and reserves a theoretical 300 s fitting/miscellaneous allowance per round for
the shared-action model (previous head model: 60 s). This is a planning estimate,
not a measured runtime bound. Wall/Slurm limits remain the controlling cap.

## Development provenance

Before freezing, local wide-head, shared-head and shared-head/outcome-balanced
prototypes reused only old training snapshots (including their former grouped
holdouts). These are development diagnostics, not new independent validation.
The first wide prototype mostly abstained. The shared balanced prototype had
one rescue and no losses among 20 inner-tuning states at t=768 s; the outer
groups did not establish a general improvement. The new cloud run is needed
to judge this hypothesis, not to confirm a presumed success. Fresh acceptance
35000..35127 was not used in these diagnostics. Final test remains sealed.
