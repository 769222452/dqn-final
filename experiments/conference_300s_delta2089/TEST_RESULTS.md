# Pre-deployment validation, 2026-12-04

Environment: local Python 3.11; BLAS/OpenMP thread limits 1. Production shared source is unchanged.

1. New incremental tests plus the existing 300 s retraining, retraining, learning, certification, objective and surrogate suites: **145 passed, 129.30 s**.
2. Added an independent oracle-artifact callback test after inspecting `Certifier.fork`'s function-closure behavior. Re-ran the complete incremental suite: **19 passed, 1.33 s** (18 prior tests plus the new test).
3. The cloud entry reruns the combined suite (expected **146**), then the fresh teacher/qualification and a full 300 s certified flight before RL. These cloud checks are required; local unit tests are not substituted for a real flight.

Coverage includes command accumulation and saturation, 12 s versus 3 s clocks, exact command-memory restore, parent-state isolation, closed-loop continuation after an intervention, complete five-action labels, inconsistent baseline rejection, retained negative labels, frozen-network reload, 2089 allowlist and branch-local oracle artifacts.

Commands:

```bash
python -m pytest -q --import-mode=importlib experiments/conference_300s_delta2089/tests experiments/conference_300s_retrain/tests experiments/conference_retrain/tests tests/test_learning.py tests/test_certified_flight.py tests/test_aoa_objective.py tests/test_aoa_surrogate.py
python -m pytest -q --import-mode=importlib experiments/conference_300s_delta2089/tests
```
