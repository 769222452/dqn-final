# V4R time-local API, no lookahead, revision 1 (2026-12-03)

Frozen before the first fit. This is a new algorithmic experiment, not an
equivalent engineering speedup. Historical experiments and outputs stay intact.

The user authorizes iterative code changes and cloud evaluation. Retain all
2091 shapes, the certified physical chain, true dual OCP, integration/audit
precision, the 8 s transition/lock, disturbance, reward, hit tolerances and
original complete train/acceptance gates. Lookahead stays OFF by explicit user
instruction. Fixed RL is deferred; fixed classical comparisons remain.

## Algorithm and data

- Seed 17, five differential advantage MLPs, now 30-16-16-31. Adam, OOB
  checkpoint selection, loss, 3000 step cap and reward remain unchanged.
- Eight stages, in order at 1152,1104,1056,1008,960,912,864,816 s. A new stage
  can replace the parent only at its single declared 48 s boundary. Everywhere
  else it delegates to the frozen parent, including all accepted later stages.
  Hence one-macro-then-parent labels have the same continuation as deployment.
- Fixed shuffle seed 20261203, alternate two halves of the original 128
  training disturbance scenarios. Each round uses 64 scenarios and BOTH target
  strata: up to 128 states, every one of the 31 actions. Unreachable states and
  scientific failures remain recorded. Never combine labels across clocks or
  parent identities. No zero/negative label filtering.
- Whole-scenario outer 20% holdout; inner 20% of the remaining scenarios selects
  the original margin from {0,.01,.03}. Five networks fit the remaining groups,
  retaining their grouped OOB checkpoint procedure. Support bounds are fit-only
  min/max plus 0.25 fit standard deviations. Out-of-support states delegate to
  parent. Bounds are an applicability check, not a physical safety certificate.
- Outer validation only passes with positive scenario-mean realized advantage
  and at least one nonparent choice. It never selects a threshold or refits.
  Original full 256-case training and 256-case acceptance gates then apply:
  G gain >0 / >.005 respectively, no net hit loss, no increased physical
  violations or other scientific failures. Integer-bound rejection unchanged.
- Every stage stores weights, normalizers, groups, time/support guard, complete
  input/config/parent identities and immutable consumption of all action tables.
  Resume verifies original evidence; no automatic scientific failure retries.

## Splits, budget and outcome

Train 22000..22127 and dev 21000..21031 unchanged. New acceptance 27000..27127;
new final test 28000..28063, both original target strata, same frozen generator.
These replace already-inspected development/acceptance/test results, not the
task distribution. Final test is never used in fitting or strategy acceptance.
If no stage is accepted, mark NEEDS_REVISION and leave final test unopened.

48 workers, numerical threads 1, 24 h total, 18 h training soft limit, 6 h
test/drain reserve, original resource/affinity/memory and engineering checks.
Do not overlap a second paid 48-core allocation with the current run. A stopped
or failed job releases its allocation; further modifications require a new
source commit and independent experiment identity/output, preserving evidence.

When a stage is accepted, freeze and run all five original comparison methods
on 128 fresh test cases each. SUCCESS requires the unchanged paired .005 gate
versus both original morph rule and strong morph PC, and a positive lower 95%
scenario-cluster bootstrap G-difference bound. Otherwise NEEDS_REVISION. This
extra uncertainty check does not relax any original acceptance/safety rule.
One fitting seed is feasibility evidence, not final multi-seed proof. Failed or
negative results remain available. Further development after opening test uses
new untouched test scenarios; never silently retune on final test.
