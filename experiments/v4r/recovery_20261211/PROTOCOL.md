# V4R early-recovery pilot (separate from the stopped DAgger run)

This is a **new diagnostic experiment**, motivated by the 2026-12-11 analysis of
the frozen v12 result. It does not amend the original `full_dagger_convergence`
protocol, claim a new success rate, or open its final test cohort.

## Frozen inputs and physical contract

- Parent: v12 policy content SHA-256
  `11d5ba75d75fe7c3f28e1106aec325463bb3909afe6912b963c452f780439167`.
- R11 training collection: scenario seeds 80000–80399, both original F/M
  targets; no development (90000–90399) or final test (91000–91799) case is
  eligible for this pilot. The actor content SHA-256 is
  `676ac02ee759665f4fad050bb35a95e3d932947044aeb93bb463b6b4381a99e7`;
  `index.json` file SHA-256 is
  `7a3de2e217350bf3ae05007281eaaea9b241a13ead7c0f28a00386a23517f6fb`;
  `collection_manifest.json` file SHA-256 is
  `f5602c2aa9dcd459fd778a3056d77408543f22070cf91a86bdc100ca6428d541`.
  The complete collection index is validated before selection.
- Physical configuration: `configs/v4r_decision_restart_s23.yaml`, unchanged
  1200 s mission, P2 aerodynamic model, 2091 geometries, 8 s transitions,
  3 s certified execution, and true OCP fallback. No lookahead is enabled in
  the active runtime. The resolved configuration, actual referenced files,
  source tree, policy bytes, original collection manifest and index are hashed
  in `manifest.json` before any flight. Every subsequent command checks them.
- Select from R11's **historical actor outcome**, not from the v12 development
  set: 8 failures and 4 successes in each F/M group, 24 cases total. Within
  each group, take deterministic quantiles of the archived `k_lift/k_drag` ratio
  to cover mismatch. This hidden ratio is used **only to choose an offline
  pilot cohort**. It is never supplied to a candidate or deployed policy.
- Parent runs one full v12 certified flight per selected case. At 48, 384 and
  576 s, save the complete restorable plant and controller state if the flight
  reaches that time. Record necessary range and speed margins at each available
  checkpoint and at every recorded 3 s parent state; report the first recorded
  negative margin. A negative margin does not prove initial infeasibility.
- At each snapshot, the original learned-drag teacher records its base-predict
  status. A fixed list of local six-parameter proposals stays within the
  existing parameter bounds and `DELTA`; completed plan phases are held.
  Incomplete nominal trajectories cannot receive a terminal score. Up to six
  complete/path-feasible proposals are retained. The nominal model is a screen
  only; it does not produce a certified label or a task success claim.
- For each state, run one certified baseline suffix, then at most six candidate
  suffixes from exactly the same state. Override only one 48 s plan; afterwards
  the same frozen v12 network replans on the state reached by that branch.
  Compare the original complete-task `G`, hit, failure, safety and F/M outcomes.
  The returned `evidence_stats` and wall time cover the **suffix only**; the
  parent full flight log is separate. Every output retains the full denominator.
- Limit newly launched certified suffixes to **20 total** in this pilot,
  counting baseline and candidate attempts (including interrupted evidence)
  across all cases and all `pair` calls. Concurrent suffix launches are blocked. A larger trial needs a
  separately versioned protocol and experiment identity. A partial gzip log
  or unresolved lock blocks automatic retry and must be inspected. No failed
  flight is deleted, rerun automatically or converted to a valid return.
- Before accepting a cached parent, screen, baseline or pair, verify its
  content identity, frozen state and policy identity, and source evidence
  bytes. Progress summaries preserve the actual partial denominator, distinct
  rescued/harmed cases, F/M strata, return changes, safety and wall time.

## Gates

The pilot establishes a useful action direction only when a candidate has a
positive **same-state certified** complete-task advantage and does not create
unacceptable safety losses in the successful controls. Report rescued and lost
cases separately; individual positive pairs are not an 800-case success-rate
estimate. A new learned policy would require a separately versioned training
protocol, internal scenario-level holdout, a paired full development evaluation
and explicit adoption gate. The unopened final test remains reserved for a
frozen, independently selected policy.

Teacher-status masking is a correction to imitation-label quality, not itself
reinforcement learning. This pilot does **not** train a policy. The optimistic
energy margins and the P4 CL/transition audit are diagnostics and do not alter
control, certification, rewards or physical parameters.
