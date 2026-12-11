# V4R recovery P1: full 24-case certified expansion

This is a separate, versioned follow-up to `recovery_20261211`. The first
pilot's 20-suffix limit and evidence remain immutable. This experiment repeats
the frozen 24-case cohort under its own source and experiment identity, then
completes every reached checkpoint's same-state certified comparisons. It does
not resume the stopped DAgger training or open development/final-test cases.

## Frozen scientific inputs

- The R11 training collection, original frozen source, v12 policy, resolved
  `configs/v4r_decision_restart_s23.yaml`, P2 aerodynamic library, 2091
  geometries, 1200 s mission, 8 s transitions, 3 s certified execution, real
  OCP fallback, reward, constraints and terminal tolerances are unchanged.
- `driver.py` verifies the R11 actor, index and collection manifest SHA-256,
  policy content SHA-256, physical dependencies, source commit and clean tree.
- The selection rule and all 24 selected case objects must equal the first
  pilot. Their canonical content SHA-256 is
  `2588150d82324eec598d94efe4608d0a2d4ef15e30cf2391a5e19b2087f8612b`.
  The first pilot's manifest file SHA-256 is
  `e1bf9e6a5c961d8c225a3edebe972d914dc005eac09d887124721de2b3b10769`.
- Parent checkpoints remain 48, 384 and 576 s. At each reached checkpoint,
  the same ten nominal local directions and the same six-parameter deployment
  box are used. The six best complete and path-feasible nominal proposals are
  retained in the original order. No nominal result is a certified advantage.

## Execution and budget

- For each selected case, run one complete frozen-v12 parent flight and keep
  its original gzip evidence, state snapshots and 3 s energy-margin trace.
  For every reached checkpoint, retain the full nominal screen, run one
  no-intervention certified suffix, then each retained candidate suffix from
  the identical complete state. Override one 48 s plan; the frozen v12 policy
  replans on the resulting state thereafter.
- The structural maximum is 24 cases × 3 checkpoints × (1 baseline + 6
  candidates) = **504 certified suffix attempts**. Every attempted baseline
  or candidate, including incomplete evidence, counts. No extra actions,
  checkpoints or cases may be added to consume unused budget. Actual counts
  can be lower if a flight ends before a checkpoint or the screen finds fewer
  than six candidates.
- Run certified suffixes serially under the global lock. This avoids load
  changes to wall-clock guarded certification branches. Output goes outside
  the source worktree. Before each certified flight, require 3 GiB of free
  disk space plus a 512 MiB per-flight margin. Do not
  delete or automatically retry failed/incomplete evidence. Each stage checks
  cached result, source, state, policy and gzip terminal-result identity.
- Preserve all failures, nominal `NOT_FOUND`, incomplete screens, zero and
  negative advantages, safety losses and unrun states. Never classify an
  untested candidate as a zero-advantage action.

## P1 and P2 decision evidence

- Report the fixed rank-0 candidate at 48 s separately from the best
  *observed* candidate. Count rescued/harmed **distinct cases** as well as
  pairs, with F/M strata, full mission return, hit, terminal errors, failure
  category, safety margin and measured wall time. The best observed action is
  diagnostic and is not a deployed policy result.
- For nominal-ranking reliability, compare candidates only **within the same
  state** using their frozen nominal rank versus certified full-task return.
  Preserve ties and saturating returns. Report top-1 sign, hit transition,
  observed regret, rank inversions and missing certification coverage. Examine
  the recorded 3 s commands and executed actions to identify delayed effects
  through plan memory. Do not pool nominal scores across unrelated states.
- Verify every no-intervention suffix against its parent trajectory decision
  by decision. Inspect snapshots for an *active* 8 s morph transition. At
  least one such state must receive the same full replay check before claiming
  transition-state restoration was verified. If none of the 24 × 3 snapshots
  has an active transition, report that limit and perform a separately
  identified controlled certified-chain replay; do not count it as a recovery
  candidate or a task-success observation.
- Only after P1/P2 can a distinct reinforcement-learning experiment be
  registered. Positive candidate returns from this selected training cohort
  establish possible action value, not a new success rate. A new learner must
  use certified same-state advantages, train/validate by independent scenario,
  and undergo complete paired 800-case development evaluation before adoption.
  The final test remains closed until policy selection is frozen.
