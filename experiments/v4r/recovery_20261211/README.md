# V4R 77% diagnosis: implemented changes and evidence

The original 12-generation cloud training remains stopped. The observed v12
development result is **616/800 (77%)**; it is not a new-policy result.

## What changed

1. The original teacher correction can now optionally record why it held or
   changed a plan: base prediction completeness/feasibility, stop reason,
   terminal time, constraint margin, finite-difference status, candidate count,
   accepted count, and raw/executable deltas. New `/3` collection files carry
   a status and trace for *every* label. `--respect-label-status` excludes
   `FAILED_HOLD` and `NOMINAL_CANDIDATE_ONLY` from supervised loss while
   retaining their flights and raw records. The old `/2` path remains readable
   and is still the default. This does not retroactively reclassify old labels.
2. Bounded local recovery proposals are available in `recovery.py`; a completed
   and path-feasible nominal prediction is explicitly marked
   `NOMINAL_CANDIDATE_ONLY`. It is not an expert success label.
3. `recovery_branch.py` saves full plant and controller state and offers
   same-state certified suffix pairs. It enforces the frozen correction box,
   completed-phase hold, complete-state cache key and one-cycle override. The
   executable pilot in `driver.py` accepts only the frozen R11 training index,
   manifest and actor SHA, then binds source/configuration/physical data.
   It records necessary reachability margins at every parent state and limits
   certified baseline/candidate suffix attempts to 20 globally. Cached JSON
   and the original gzip outcome, policy and state identity are checked before
   reuse. It does not automatically start experiments.
4. `reachability.py` calculates two optimistic necessary margins from current
   observable state. It is diagnostic only. The independent read-only
   [energy audit](analysis/ENERGY_BOUND_AUDIT_ZH.md) found that all 129 v12
   certification rejects were already outside these necessary bounds **at
   their stop states**; it does not prove initial infeasibility.
5. `p4_diagnostic.py` reads the four archived full replays to separate CL
   request, nominal execution and actual execution, and records morph timing.
   The archive lacks continuous prequantization `w` and a numeric `w` for an
   interpolated geometry; those fields are null in
   [the P4 summary](results/p4_summary.json). The original archive's
   `validation.json` says `INVALID` due to a previously repaired endpoint-index
   validator bug. The original status is preserved, and the corrected
   posthoc audit must be reported separately.

## How to run the separate pilot

The previous one-case check used `ld_80010_M` at 48 s. Parent, restored baseline
and candidate all hit with complete-task `G=1`; the candidate advantage was 0.
A read-only replay audit compared the parent and restored baseline for all
384/384 remaining certified 3 s decisions and found exact agreement in the
recorded actions and states. This is a control check, not a recovery success.

Run from a **clean committed copy** with the original physical assets present.
Set `PYTHONPATH=src` and `TARGET_RL_CONFIG=configs/v4r_decision_restart_s23.yaml`.
Use an output directory outside the source worktree. The `select` command reads
only the R11 training archive and its v12 parent policy. Each later command
rechecks actual input bytes and the committed source. Example arguments below
assume the independent results branch is available locally:

```bash
python experiments/v4r/recovery_20261211/driver.py --out /external/recovery-pilot select \
  --round11 /external/v4r-evidence/raw/results/seed_17/round_11 \
  --policy-v12 /external/v4r-evidence/raw/results/seed_17/policy_v12.json
python experiments/v4r/recovery_20261211/driver.py --out /external/recovery-pilot parent --case-id ld_80010_M
python experiments/v4r/recovery_20261211/driver.py --out /external/recovery-pilot screen --case-id ld_80010_M
python experiments/v4r/recovery_20261211/driver.py --out /external/recovery-pilot pair --case-id ld_80010_M --max-new 20
python experiments/v4r/recovery_20261211/driver.py --out /external/recovery-pilot summary
```

The selected case IDs are in `manifest.json`; `ld_80010_M` belongs to the
selection from the frozen R11 archive used here. `parent`, `screen` and `pair`
are explicit, resumable stages. The runner never opens the final test, trains
a network or launches a cloud job. See [the pilot protocol](PROTOCOL.md) for
fixed selection, budgets and interpretation. An interrupted gzip or stale lock
requires inspection; the runner never silently retries a scientific flight.
