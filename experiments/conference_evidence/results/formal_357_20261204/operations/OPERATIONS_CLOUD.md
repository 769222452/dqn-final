# Conference 2091 v2 cloud pilot and formal batch

This is a separate source/output namespace. The first pilot (`39282876`, source
`d861f1a`) remains preserved. V2 adds exact step-end state logging, then reruns
the five full-flight pilot cases before the 357-case formal matrix. No existing
V4R allocation, source, or output is touched.

## Local packaging after the new source commit

Use the frozen v2 plan copies in this directory. The source checkout must be
clean and committed. `package_source.py` rejects dirty checkouts, records commit
and tree IDs, and stores SHA256 for the archive, plan, and every source file.

```powershell
python E:\work\conference-evidence-ops-20261203-v2\package_source.py --repo E:\work\conference-300s-2091-evidence --plan E:\work\conference-evidence-ops-20261203-v2\conference_pilot_plan.json --out E:\work\conference-evidence-ops-20261203-v2\package
python E:\work\conference-evidence-ops-20261203-v2\prepare_formal_manifest.py --source-manifest E:\work\conference-evidence-ops-20261203-v2\package\source_manifest.json --full-plan E:\work\conference-evidence-ops-20261203-v2\conference_full_plan.json --out E:\work\conference-evidence-ops-20261203-v2\formal_manifest.json
```

Do not reuse or overwrite the v1 package. Confirm the new manifest's commit is
the just-tested logging-fix commit.

## Transfer and pilot

The authorized `BSCC_SSH_PASSWORD` must stay only in the current process
environment. Use the pinned-host-key helper
`C:\Users\LENOVO\.codex\v4r-cloud-20261203\bscc.py`.

1. Execute local `cloud_dirs.sh` remotely with `bscc.py exec`.
2. Upload `package/conference_source.tar.gz`, `package/source_manifest.json`,
   `conference_pilot_plan.json`, `conference_full_plan.json`, and
   `formal_manifest.json` to
   `/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/incoming/conference_300s_2091_v2_20261203/`.
3. Upload `verify_package.py`, `verify_formal.py`, `pilot_driver.py`,
   `cloud_prepare.sh`, `cloud_submit.sh`, `pilot_run.sh`, `pilot_job.sbatch`,
   `formal_driver.py`, `formal_prepare.sh`, `formal_run.sh`,
   `formal_job.sbatch`, and `formal_submit.sh` to the matching
   `deployment/conference_300s_2091_v2_20261203/` directory.
4. Execute `cloud_prepare.sh` once, inspect the SHA/plan/asset verification,
   then execute `cloud_submit.sh` once. It allocates 8 CPUs/32 GiB and runs five
   complete 1200 s flights (one A-E each). Inspect their summaries, raw steps,
   identities, proofs, and errors before formal submission.

## Formal 357-case run

After the v2 pilot exits and all five cases have process-level outputs without
runner errors,
execute `formal_prepare.sh` once, inspect its source/plan/asset verification,
then explicitly execute `formal_submit.sh`. Formal submission is never
automatic. It requests 32 CPUs/128 GiB for at most 24 h and runs 30 independent
case processes concurrently. Alongside a 48-CPU V4R allocation, that is 80 of
the account's recorded 96-CPU quota; Slurm applies the actual limits.

All outputs live under `deployment/conference_300s_2091_v2_20261203/formal/`.
Each case writes its own `results/full/<case>/identity.json`, `steps.jsonl`,
`summary.json` or `error.json`, and `run/proofs/`. Each allocation writes
`attempt-<job>/logs/<case>.log`, `case_events.jsonl`, and
`driver_summary.json`. The scheduler checks source/case/file hashes before
skipping a completed case. Existing partial/error cases are marked blocked and
are **never** rerun automatically. One process error stops new launches after
in-flight cases finish. Each process has a documented 5.5 h operational timeout;
timeout leaves its partial output and a blocked marker. The driver starts no
new case after 18 h to leave up to 6 h for in-flight work before the 24 h cap.

If the job ends normally with `NEEDS_CONTINUATION`, rerunning the **submission
script** after examining the summary starts a new allocation for only untouched
cases. `COMPLETE` refuses further submission. `BLOCKED_CASES` also refuses
further submission until the issue is investigated; original data remain.
Scientific failures that finish and produce `summary.json` remain in the
analysis denominator. Do not interpret process exit 0 or a `summary.json`
alone as mission success.

## Freeze, shard, and download all evidence

The formal 357-case flight job finished with all case summaries reporting
`SUCCESS`. The first auxiliary Slurm analysis allocation failed before starting
because its node rejected `unshare`. A second allocation stayed pending because
the compatible nodes were full, and was cancelled before starting. To avoid
holding the completed flight evidence in the queue, the 1,071 original
`identity.json`, `summary.json`, and `steps.jsonl` files were copied as a
SHA256-verified read-only snapshot to the matching clean local scientific
source checkout. The frozen analyzer completed there. Its 13 output files,
Chinese report, and `ANALYSIS_PROVENANCE.json` were uploaded to the cloud and
verified byte-for-byte. The temporary 178 MiB transfer archive is retained in
OPS but excluded from delivery shards because the original case files are
included separately; its SHA256 receipt and provenance remain in the delivery.
No flight or scientific algorithm was rerun or changed.

The generic packaging allocation asked for 16 GiB on a node with less
unallocated memory, so it was cancelled while pending. A 1 GiB allocation then
exited before packaging because that node provides Python 3.6.8. The separate
`finalize_formal_py36.py` has the same delivery checks and streaming ZIP/SHA
logic, with only type annotation and `zipfile` API syntax adapted for Python
3.6. Synthetic integrity tests passed. The original `finalize_formal.py` is
retained, and both failed/pending allocation records remain in the evidence.

After all 357 case directories have scientific summaries and `cloud_results.py`
has produced `formal/analysis/CLOUD_EVIDENCE.json`, upload
`finalize_formal.py` and `finalize_formal.sh` to the cloud OPS directory. Run
`finalize_formal.sh` once. It refuses an existing delivery, an active formal
driver, non-`COMPLETE` driver status, missing case summaries, errors, missing
analysis, or mismatched source/plan/archive identity. Scientific failures with
valid summaries remain in the 357-case denominator.

The output is `delivery-formal-357/`: `DELIVERY_MANIFEST.json`, its SHA256
receipt, and independently verifiable ZIP shards in `shards/`, each at most
15 MiB. Raw case files are grouped by scenario and split as needed; every
original `steps.jsonl`, `run/proofs/*`, `identity.json`, `summary.json`, and
`error.json` is included. Separate operations shards preserve the pilot,
formal scheduler records/logs, inputs, analysis, and cloud operation scripts.
Each ZIP contains `SHARD_MANIFEST.json` with the SHA256 and size of every raw
member. The source archive remains in the incoming directory and is pinned by
SHA256 in the delivery manifest; the exact source tree is also on the results
GitHub branch. No cloud source, original result, cache, or proof is removed.

Download with the same pinned-key SSH helper and the already authorized
password **only in the current process environment**. Example command after
setting `BSCC_SSH_PASSWORD` in that environment:

```powershell
& 'C:\Program Files\python\python.exe' `
  E:\work\conference-evidence-ops-20261203-v2\download_formal.py `
  --remote /publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/conference_300s_2091_v2_20261203/delivery-formal-357 `
  --out E:\work\conference-evidence-results-20261203
```

The downloader reuses an existing local file only after its SHA256 matches,
refuses differing content, and decompresses every ZIP member to verify its
per-file SHA256. Recheck later with `download_formal.py --verify-only --out
E:\work\conference-evidence-results-20261203`. For a blocked batch, use
`finalize_formal.py --partial` with a *new* delivery name after preserving and
reading the failure state; the manifest will explicitly say `PARTIAL`.

## Runtime budget from v1 pilot, not a guarantee

The five actual nominal case wall times were A 241.84, B 244.88, C 319.48,
D 297.63, E 235.97 s. Extrapolating these to the 21 scenarios and seven
independent D/E seeds yields about 26.5 CPU-hours of flight work. At perfect
30-way utilization the lower bound is about 53 minutes, before setup, I/O,
long tails, and scenario-dependent OCP calls. A practical planning range is
roughly 1.5–4 h for the formal matrix; only the v2 pilot and early formal
throughput can narrow it. The 24 h/5.5 h caps bound operational cost rather
than changing any aerodynamic, dynamical, or certification tolerance.
