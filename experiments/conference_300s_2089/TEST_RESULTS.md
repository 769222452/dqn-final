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
