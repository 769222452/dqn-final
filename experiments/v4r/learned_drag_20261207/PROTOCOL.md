# Learned-drag strong PC: preregistered independent paired test, 2026-12-07

Written and committed before any flight on the test seeds below is run.

## Question

Does the strong predictor-corrector, with a drag model learned from certified
flight telemetry inside its own nominal prediction, hit more targets than the
unchanged strong PC on fresh disturbance scenarios?

## Methods (both through the same certified chain and configuration)

- `strong_pc_morph`: `target_rl.v4r.flights.pc_flight`, the unchanged strong PC
  (legacy `pc_strong`, phases 400/800 s, 48 s cycle).
- `learned_drag_pc_morph`: `target_rl.v4r.drag_residual.learned_pc_flight` with
  - `drag_model.json` (content sha256
    `df6219a14a5997056aa16c10b88b9b0df3858a2fa2b010e5a370281726a183a7`, file hash in
    `MODEL.sha256`), fitted by `scripts/v4r_learned_drag.py fit` from 128 strong-PC
    telemetry flights on model-fit scenarios 66000..66063 (`telemetry_index_66000.json`,
    source commit c7861f8, clean). The recorded `index_sha256` refers to the original
    CRLF index file; the committed copy differs only in line endings.
  - `--certifier-q-margin 0.05`: every phase's dynamic-pressure ratio is capped at
    0.95 k_rho (measured density), in prediction and execution. The value was fixed a
    priori, not tuned.

Unchanged: config `configs/v4r_decision_restart_s23.yaml`, all 2091 geometries, P2,
1200 s task, 8 s morph transition, 3 s execution, certifier, independent audit,
hidden truth plant and disturbances, success tolerances 5 km and 25 m/s.

## Test set

Disturbance seeds 71000..71255 (256 scenarios), each with its F and M target from the
frozen V4R target sampler: 512 cases per method, 1024 certified flights. These seeds
are outside every configured split (21000..35127) and outside the model-fit seeds;
they have not been run by anyone before this test.

## Outcomes and analysis

Primary: hit rate per method and the paired hit-rate difference (learned minus strong
PC). Secondary: mean G, mean |dD|, mean |dV|, failure categories, physical
violations, total failures, switches, rescued and lost cases.

Uncertainty: 10,000 bootstrap resamples of the 256 whole disturbance scenarios, both
targets kept together; descriptive 95% intervals.

Claimed success only if the learned PC hit rate is above 90% and the 95% interval of
the paired hit difference excludes zero. Otherwise the result is reported as is.

## Execution rules

One 48-CPU, 128 GiB allocation, no requeue, 90 min cap. Output directory created
exclusively; every flight streamed to `flights.jsonl` with compressed evidence and its
hash. No case is removed or rerun; an engineering error stops the job and is reported.
No method, model or setting is changed in response to the outcome.

## Development history (not evidence)

On the already exposed seeds 34000..34063 (128 cases): strong PC 112/128; learned PC
without cap 120/128 with one certification rejection (34061_M: the certifier audits
dynamic pressure with the standard density, 80.2 kPa, while the measured value was
64 kPa); learned PC with the 0.05 cap 123/128, no total failures. In-sample on the
model-fit seeds: strong PC 103/128, learned PC without cap 121/128.
