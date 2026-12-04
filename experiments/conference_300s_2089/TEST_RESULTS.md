# Validation before cloud submission

2026-12-04, Windows Python 3.11, BLAS/OpenMP threads=1:

```text
133 passed in 43.69s
```

```bash
python -m pytest -q --import-mode=importlib experiments/conference_300s_2089/tests experiments/conference_retrain/tests tests/test_learning.py tests/test_certified_flight.py tests/test_aoa_objective.py tests/test_aoa_surrogate.py
```

The copied wrapper tests were adapted to the intentional candidate-set change: 2089 allowed entries in the unchanged 2091-row raw table, initial geometry F8D_01412, candidate-list identity in proxy metadata, and explicit geometry IDs in mock flight records. Their first run exposed three obsolete fixture expectations; these were corrected without changing production physics, tolerances, or training rules.

New assertions verify the training, surrogate, evaluation, resource, seed and mode settings match the original protocol exactly; the original absolute-CL training, policy and rollout functions are called directly; exactly the two named geometries are excluded without reindexing; the replacement initial geometry is independently selected by the original rule; and stale or altered candidate-set proxy identities are rejected.

Cloud entry must repeat these tests and pass fresh proxy qualification plus both complete 300 s certified smoke flights before RL. Local unit tests do not establish a successful flight or successful learning result.


Budget amendment validation (2026-12-04): **139 passed in 44.29s**.
The six added tests cover exact consecutive-12 stopping (including reset on acceptance and removal of the 8-round shortcut), rejecting unrelated protocol edits, exact checkpoint/weight/label/history inheritance, keeping an already reached 12-round stop, and rejection of corrupt/incomplete parent checkpoints. The 300-round cap/idempotent resume wrapper test uses a cheap deterministic training stub; production flight code is unchanged.


Path-relocation fix: **140 passed in 44.08s**, Windows Python3.11.
The new regression executes the real repository path guard and LookaheadGuard qualification: the old cross-root artifact path must fail; the byte-identical regular-file copy in the current root must pass; tampered weights must fail verification. No production path check is bypassed.
Previous cloud job39306151 passed139 tests in185.96s but failed the subsequent real-flight initialization due to an out-of-root qualification symlink. Training never resumed in that job; it exited and released its allocation. This failure motivates the added integration regression and physical artifact copy.
