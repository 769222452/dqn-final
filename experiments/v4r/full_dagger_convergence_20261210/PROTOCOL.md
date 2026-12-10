# V4R complete-flight multi-generation DAgger experiment

This experiment extends the frozen R0–R2 planner-distillation and DAgger loop
to five independent training seeds and at most 30 generations. Every collection
and evaluation flight uses the unchanged certified V4R execution chain,
`configs/v4r_decision_restart_s23.yaml`, all 2091 candidate geometries, P2,
the 1200 s mission, 8 s morphing, 3 s execution, true-OCP fallback and the
existing F/M target sampler. The frozen teacher is the anchored NN drag model
in `../mbrl_policy_20261208/nn_drag_model.json`, with q cap margin 0.05.

## Frozen cohorts and budgets

Five independent fitting seeds are 17, 23, 41, 59 and 83. Each seed has its
own 1600 disturbance scenarios, and each scenario carries both F and M targets:

| Fit seed | Training scenario seeds |
|---:|---:|
| 17 | 80000–81599 |
| 23 | 82000–83599 |
| 41 | 84000–85599 |
| 59 | 86000–87599 |
| 83 | 88000–89599 |

The frozen development cohort is 90000–90399 (400 scenarios, 800 flight cases).
The unopened final test cohort is 91000–91799 (800 scenarios, 1600 flight
cases). None overlaps the NN teacher fit, historical R0–R2, or configured V4R
splits. Existing sampler rules are retained. Their target coverage, including
any narrow M cluster, is measured and reported without changing targets.

R0 uses the teacher to fly and label each training seed's same 1600 scenarios.
R1–R29 use the previous student as actor and the frozen teacher to relabel its
visited states. Each new version fits the full historical aggregate for that
seed. Round-specific sample keys keep repeated visits distinct; all visits to
the same physical scenario are assigned to the same 25% internal holdout fold.
No incomplete or failed flight disappears from collection counts. The frozen
policy architecture, optimizer, 48 s high-level cycle, action bounds and
student execution remain the historical V4R definitions.

All generations are scored on the same development cohort. Model selection
maximizes development hit count, then mean task return, then prefers the
earlier generation and lower fit seed. Every generation remains archived.
The final test is opened only after all five seeds finish and selection is
frozen. The selected model, the five per-seed historical best models and the
unchanged strong PC are evaluated once on the same test cohort; the selected
model is not changed after observing test results.

## Empirical stopping rule

Minimum eight and maximum 30 generations per seed. In a five-generation
window, (1) historical-best development hit-rate improvement is less than
0.5% relative to its preceding best, (2) the mean normalized output difference
between adjacent policies on an R0 training-state probe is below 0.03, and
(3) internal holdout error does not increase more than 1% from the first to
last generation. All three must hold for three consecutive windows.
`EMPIRICALLY_STABLE` is descriptive, not mathematical convergence or a global
optimum claim. Other explicit statuses are `UNSTABLE`,
`INSUFFICIENT_EVIDENCE`, and `MAX_GENERATIONS_REACHED`.

The main endpoint is the scenario-paired hit-rate difference from strong PC,
with 95% intervals resampling whole disturbance scenarios, keeping their F/M
cases together. Retain all failures and complete denominators. Record return,
range/speed errors, physical and certification failures, morph events and time.
The historic preregistered >90% hit-rate gate is not silently redefined as a
success claim for this new experiment.

The cloud workflow runs one seed-generation stage per Slurm job with no
requeue. Collections and evaluations advance at most 800 new flights per job;
the full frozen cohort is still required before fitting, selecting, or reporting.
A successful stage submits the next; any engineering failure stops
the chain and preserves all data. No existing experiment output is overwritten.
