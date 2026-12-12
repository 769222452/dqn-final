# Recovery expansion operations

The frozen protocol is in [PROTOCOL.md](PROTOCOL.md). This independent run
repeats the same selected 24 R11 **training** cases and permits up to 504
certified suffix attempts. It never reads or changes the 20-attempt pilot
output. A recorded `NOT_FOUND`, negative advantage, failed flight or partial
gzip remains part of the evidence.

From this repository root, with the pinned scientific Python:

```text
python -B experiments/v4r/recovery_expanded_20261211/driver.py --out E:/v4r_recovery_expanded_20261211 select --round11 D:/work/v4r-dagger-results-20261211/evidence/v4r_dagger/20261211/raw/results/seed_17/round_11 --policy-v12 D:/work/v4r-dagger-results-20261211/evidence/v4r_dagger/20261211/raw/results/seed_17/policy_v12.json
python -B experiments/v4r/recovery_expanded_20261211/run_all.py --out E:/v4r_recovery_expanded_20261211
```

The output volume is the user's `E:` USB drive, verified to have over 36 GiB
free before the run. Keep it connected throughout execution. The source must
be committed and clean before `select`. Repeating `run_all.py`
verifies and skips complete cached results; it refuses unresolved partial
flight evidence and does not automatically retry a failed scientific task.
The orchestrator stops before a case if the output volume has less than 3 GiB
plus a 512 MiB per-case reserve; the driver repeats this check immediately
before every certified flight. `operations.jsonl` is a separate operational
progress log; the scientific outputs remain the content-addressed JSON and
raw gzip evidence under `cases/`.

`run_all.py` invokes each existing driver stage in a fresh Python process.
The certified flight sets process-local `CF_RUNTIME` and model caches; keeping
those globals in one long-lived operations process would make the next frozen
identity check fail. This isolation changes no driver arguments or science
settings.

After a complete run, use `replay_equivalence.py` on each certified baseline,
then run `../recovery_rank_20261211/analyze.py` on this evidence directory to
analyze same-state nominal ranking versus certified task return. A new
policy needs a separate training protocol and a complete paired development
evaluation. The 800-case final test remains unopened here.

The version 2 summary counts baseline violations once per recorded baseline.
It separately reports affected parent cases and pairs that share a failed
baseline. A complete case requires each reached checkpoint to have its screen,
verified baseline and every retained candidate. Read older version 1 summaries
with their original pair-level counting convention. Never write revised
summaries into a frozen run from another source revision.
