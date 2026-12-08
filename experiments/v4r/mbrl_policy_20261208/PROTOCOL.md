# MBRL policy control: preregistered iterative distillation and independent paired test, 2026-12-08

Written and committed before any flight on the development, selection or test
seeds below is run.

## Question

Can a small policy network replace the online optimizer in flight? The planner
that improves plans inside a physics+data fused world model is distilled into a
network that flies on its own; an iterative on-policy relabeling loop (DAgger)
collects the states the policy itself reaches. Does the resulting controller,
one forward pass per 48 s cycle with no optimization at flight time, hit more
targets than the unchanged strong PC on fresh disturbance scenarios?

## Controller (both through the same certified chain and configuration)

- `strong_pc_morph`: `target_rl.v4r.flights.pc_flight`, the unchanged strong PC.
- `mbrl_policy_morph`: `target_rl.v4r.policy_control.policy_flight` with
  `PolicyController`:
  - world model fused into the teacher planner: the certified chain's nominal
    physics with `nn_drag_model.json` (schema `v4r-learned-drag-nn/2`, content
    sha256 `b184be53c83a1b6bac61a7d4d8d68b240913cb302ff616d40f43d1fcb4a1abf9`,
    file hash in `MODEL.sha256`), the anchored 5-member NN drag-residual ensemble
    fitted by `scripts/v4r_learned_drag.py fit --kind nn` from the same 128
    strong-PC telemetry flights on seeds 66000..66063 used by the frozen polynomial
    model (`experiments/v4r/learned_drag_20261207/telemetry_index_66000.json`).
  - policy network: two heads, 30 onboard features (the flight's own
    `features(True)` including its coarse onboard prediction, phase one-hot,
    current morph, fused-model drag scale, and the plan currently being flown),
    hidden 48-48, tanh. The plan head outputs the absolute first-cycle plan;
    the correction head outputs a per-cycle change hard-limited to
    `DELTA = [.08, .08, .3, .1, .25, .3]` in the (r, w) parameter box.
  - training: Adam, 20000 steps cap, lr 1e-3, batch 256, early stop patience 16
    on a 25% whole-scenario holdout (reporting only), seed 20261208; the same
    fit hyperparameters for every round.
  - the certifier dynamic-pressure cap margin 0.05 is embedded in the policy and
    applied to every executed phase r, as in the learned-drag PC.

Unchanged: config `configs/v4r_decision_restart_s23.yaml`, all 2091 geometries,
P2, 1200 s task, 8 s morph transition, 3 s execution, certifier, independent
audit, hidden truth plant and disturbances, success tolerances 5 km and 25 m/s.

## Iterative loop and selection (runs before the test seeds are touched)

- R0: the learned-drag planner flies 66400..66655 (256 scenarios, 512 flights)
  and labels its own plan at every 48 s cycle -> policy v1.
- R1: v1 flies 66656..66911, the planner relabels the states v1 reaches -> v2
  (trained on R0+R1).
- R2: v2 flies 66912..67167, the planner relabels -> v3 (trained on R0+R1+R2).
- Flights that end inside their first cycle carry no correction label; they are
  dropped from the fit and counted (`SKIPPED_SHORT_FLIGHTS`), never rerun.
- Selection on 68000..68015 (16 scenarios, 32 cases each): `select_policy.py`
  picks the policy with the most dev hits; ties go to the later round. This
  rule, the seeds and all hyperparameters above are fixed before the loop runs.

## Test set

Disturbance seeds 72000..72255 (256 scenarios), each with its F and M target
from the frozen V4R target sampler: 512 cases per method, 1024 certified
flights. Outside every configured split (21000..35127), outside the drag-model
fit seeds (66000..66063), outside every loop and selection seed. Not run by
anyone before this test.

## Outcomes and analysis

Primary: hit rate per method and the paired hit-rate difference (policy minus
strong PC). Secondary: mean G, mean |dD|, mean |dV|, failure categories,
physical violations, total failures, switches, inference wall time, dev hit
rates of v1/v2/v3, plan-data volumes, correction-head diagnostics.

Uncertainty: 10,000 bootstrap resamples of whole disturbance scenarios, both
targets kept together; descriptive 95% intervals.

Claimed success only if the policy hit rate is above 90% and the 95% interval
of the paired hit difference excludes zero. Otherwise the result is reported
as is, including a policy weaker than the planner that taught it.

## Execution rules

One 48-CPU, 128 GiB allocation, no requeue, 3 h cap. Every output directory is
created exclusively and never overwritten; every evaluation flight streams to
`flights.jsonl` with compressed evidence and its hash. No case is removed or
rerun; an engineering error stops the job and is reported. No method, model,
hyperparameter or seed is changed in response to any outcome.

## Development history (not evidence)

Local smoke on 66320..66391 (laptop, 6 workers) with the same drag model and
hyperparameters: the unanchored first NN schema biased the teacher to 0/16;
after anchoring (schema/2) the teacher flew 12/16 and 62/64. The first
single-head policy drifted (0/8, plan gaps to 0.9); the two-head structure
removed the drift. With 80-88 flights of plan data the policy reached 2/8 and
0/8 with |dD| 2.7-25 km - data-starved, near-miss but rarely inside tolerance.
These seeds are not used anywhere above. The local rounds also fixed the
observation layout (30 features) and the prev-plan input. The cloud loop is
the first run at a data scale where the distillation can be judged fairly.
