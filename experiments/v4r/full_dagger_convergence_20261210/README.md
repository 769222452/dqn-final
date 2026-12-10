# Full certified-flight DAgger run

Read `PROTOCOL.md` and `protocol.json` before running. This directory is an
independent continuation of the existing V4R R0–R2 policy-distillation loop.
It does not run the generic temperature benchmark or replace the certified
flight chain.

The cloud entry point is `cloud_job.sbatch`, which invokes `one_stage.sh` in
the existing rootless Python 3.11 runtime. Each allocation advances at most
800 certified flights from a frozen cohort; the next allocation verifies the
collection/evaluation manifest, prior rows, and evidence hashes before
continuing. `collect` and `evaluate` create their final result only when the
entire cohort is complete and audited. Any subprocess or scientific failure
stops the job chain and leaves all files in place for inspection. An operator
can place `STOP` in the operations directory to prevent another job from
being submitted after the current stage finishes.

The final output directory contains `identity.json`, each seed's `round_*/`
labels and `development_v*/` evaluations, all policy versions, model
selection, the once-opened final test, CSV/JSON summaries, figures and a
Chinese report. `done.json` means all required artifacts were generated;
earlier partial progress is never described as the final experiment result.

No source, configuration, target sampling, physical model, candidate set,
constraints or certification thresholds are changed by the orchestration.

# 96-core continuation identity

At the user's request on 2026-12-10, this branch changes only the parallel
execution allocation from 48 to 96 CPU cores and `workers` from 44 to 88.
It uses a separate source checkout and output directory. The prior 48-core
attempt remains preserved with its own immutable identity; no partial flights
are silently relabeled as 96-core results. All physics, scenario cohorts,
training rules, thresholds, model definitions, and iteration budgets are
unchanged.

## 400-scenario training amendment

At the user's request on 2026-12-10, this independent version uses 400
disturbance scenarios and 800 F/M flights per generation for each training
seed. The five training seed ranges are shortened without changing their
starting seeds. Development remains 400 independent scenarios; the final
test remains 800 independent scenarios. Five fitting seeds, 8–30 generations,
the convergence rule, physical execution chain, and 96-core/88-worker
allocation remain unchanged. The former 1600-scenario version and its raw
partial results stay in separate directories. Any imported R0 flights must
pass exact case-input and SHA-256 verification with recorded provenance.
